const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "../www");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const urls = [...html.matchAll(/<script[^>]+src="([^"]+)"/g)].map((match) => match[1]);
assert.equal(urls.length, 4);
assert.match(html, /<a class="nav-item" data-page="terminal" href="#terminal">/);
const browser = vm.createContext({ console });
for (const url of urls) {
  assert.match(url, /^\/(vendor|assets)\//);
  const source = fs.readFileSync(path.join(root, url.split("?")[0]), "utf8");
  if (url.startsWith("/vendor/") || url.includes("scene-telemetry.js")) {
    vm.runInContext(source, browser, { filename: url });
  }
}
assert.equal(typeof browser.THREE.WebGLRenderer, "function");
assert.equal(typeof browser.THREE.OrbitControls, "function");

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
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {
        classList: { contains: () => id === activePage, add: noop, remove: noop, toggle: noop },
        append: noop,
        getBoundingClientRect: () => ({ width: 800, height: 600 }),
      });
      return elements.get(id);
    },
    createElement: () => ({ getContext: () => ({ clearRect: noop, strokeText: noop, fillText: noop }) }),
  },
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
const poseTestApp = app.replace("  const themeKey =", `
  globalThis.poseTest = { state, rosSceneRoot, initScene, initCalibrationScene,
    renderMap3d, connectPoseSocket, drawPoseView, syncPoseView };
  return;
  const themeKey =`);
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

// Exercise the real visibility and hash handlers without opening video connections.
{
  const handlers = {};
  const listen = (event, callback) => { handlers[event] = callback; };
  const nodes = new Map();
  function element(id) {
    if (!nodes.has(id)) nodes.set(id, {
      dataset: {}, classList: { toggle: noop }, addEventListener: noop,
      setAttribute: noop, removeAttribute(name) { if (name === "src") this.url = null; },
      requests: 0, url: null,
      set src(url) { this.requests++; this.url = url; },
    });
    return nodes.get(id);
  }
  const document = {
    documentElement: element("html"), hidden: false, addEventListener: listen,
    getElementById: element,
    querySelectorAll(selector) {
      return selector === ".nav-item[data-page]" ? ["overview", "images"].map((page) => {
        const link = element(page);
        link.dataset.page = page;
        return link;
      }) : [];
    },
    querySelector(selector) {
      if (selector.endsWith(".stream-tab.active")) return { dataset: {
        topic: selector.includes("overview") ? "/main_camera/image_raw_throttled" : "/main_camera/image_raw",
      } };
      return element(selector);
    },
  };
  const location = { protocol: "http:", host: "clover", hash: "#overview" };
  vm.runInNewContext(app, {
    document, location, window: { addEventListener: listen, setInterval: noop },
    WebSocket: TestWebSocket, getComputedStyle: () => ({ getPropertyValue: () => "" }),
    clearInterval: noop, clearTimeout: noop, cancelAnimationFrame: noop,
  });
  const hd = element("overview-stream"), main = element("images-stream");
  function hide(hidden) {
    document.hidden = hidden;
    handlers.visibilitychange();
  }
  assert.match(hd.url, /image_raw_throttled&type=ros_compressed/);
  hide(true);
  assert.equal(hd.url, null, "A background tab releases the HD stream");
  hide(false);
  hide(false);
  assert.match(hd.url, /image_raw_throttled&type=ros_compressed/);
  assert.equal(hd.requests, 2, "Visibility restores the selected stream once");
  hide(true);
  location.hash = "#images";
  handlers.hashchange();
  assert.equal(main.requests, 0, "Hidden navigation must not request frames");
  hide(false);
  assert.match(main.url, /image_raw&type=mjpeg/);
  assert.equal(hd.url, null);
  hide(true);
  assert.equal(main.url, null);
}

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
