/* Resolve scene samples in ROS coordinates. Three.js scene roots apply the display rotation. */
(() => {
  "use strict";

  function resolveSceneSample(sample, THREE, markerFrame = "aruco_map") {
    const recent = (value, limit = 1.25) => Number.isFinite(value) &&
      value <= sample.sample_time && sample.sample_time - value <= limit;
    const vector = (values) => new THREE.Vector3().fromArray(values);
    const quat = (values) => new THREE.Quaternion().fromArray(values).normalize();
    const pose = recent(sample.pose?.received_at) ? sample.pose : null;
    const attitude = recent(sample.imu?.received_at) ? sample.imu.quaternion : pose?.quaternion;
    const range = sample.rangefinder;
    const rangeM = range?.enabled && range.valid && recent(range.last_received, sample.range_timeout)
      ? range.range_m : null;
    const mode = sample.aruco_enabled ? "aruco" : "flow";
    const lastVelocity = recent(sample.velocity?.received_at) ? sample.velocity : null;
    const velocityVector = lastVelocity && [lastVelocity.vx, lastVelocity.vy, lastVelocity.vz];
    const base = {
      mode, local_attitude: attitude || null, led: sample.led || {}, armed: Boolean(sample.armed), range_m: rangeM,
      position: null, quaternion: null, velocity: null, range_ray: null, target: null,
    };
    if (!sample.tf) return base;

    const edges = new Map();
    for (const edge of sample.tf) {
      if (edge[4] === null || recent(edge[4])) edges.set(edge[1], edge);
    }
    if (pose && pose.quaternion) {
      edges.set("base_link", [pose.frame_id, "base_link", pose.position, pose.quaternion, pose.received_at]);
    }

    const neighbors = new Map();
    function connect(source, destination, translation, rotation) {
      if (!neighbors.has(source)) neighbors.set(source, []);
      neighbors.get(source).push({ destination, translation, rotation });
    }
    for (const [parent, child, translation, rotation] of edges.values()) {
      const p = vector(translation);
      const q = quat(rotation);
      const inverse = q.clone().invert();
      connect(child, parent, p, q);
      connect(parent, child, p.clone().negate().applyQuaternion(inverse), inverse);
    }
    function lookup(source, target) {
      const visited = new Set([source]);
      const queue = [{ destination: source, translation: new THREE.Vector3(), rotation: new THREE.Quaternion() }];
      for (const current of queue) {
        if (current.destination === target) return current;
        for (const edge of neighbors.get(current.destination) || []) {
          if (visited.has(edge.destination)) continue;
          visited.add(edge.destination);
          queue.push({
            destination: edge.destination,
            translation: current.translation.clone().applyQuaternion(edge.rotation).add(edge.translation),
            rotation: edge.rotation.clone().multiply(current.rotation),
          });
        }
      }
      return null;
    }
    function point(transform, coordinates) {
      return vector(coordinates).applyQuaternion(transform.rotation).add(transform.translation).toArray();
    }
    if (mode === "flow") {
      if (rangeM !== null || pose || attitude) base.position = [0, 0, Math.max(0, rangeM ?? pose?.position[2] ?? 0)];
      base.quaternion = base.local_attitude;
      const local = pose?.frame_id || lastVelocity?.frame_id;
      const speed = lastVelocity && lookup(lastVelocity.frame_id, local);
      if (speed) base.velocity = vector(velocityVector).applyQuaternion(speed.rotation).toArray();
      return base;
    }

    // The live detected-board and VPE-anchored frames share the marker coordinates.
    const detected = lookup("base_link", "aruco_map_detected");
    const sceneFrame = detected ? "aruco_map_detected" : markerFrame;
    const observation = detected || lookup("base_link", sceneFrame);
    if (observation) {
      base.position = observation.translation.toArray();
      base.quaternion = observation.rotation.toArray();
      const speed = lastVelocity && lookup(lastVelocity.frame_id, sceneFrame);
      if (speed) base.velocity = vector(velocityVector).applyQuaternion(speed.rotation).toArray();
      if (rangeM !== null) {
        const sensor = lookup(range.frame_id, "base_link");
        const origin = sensor ? sensor.translation.toArray() : [0, 0, 0];
        const hit = sensor ? point(sensor, [rangeM, 0, 0]) : [0, 0, -rangeM];
        base.range_ray = [point(observation, origin), point(observation, hit)];
      }
    }
    if (sample.target?.active) {
      const goal = sample.target.position_in_map;
      // Prefer the stable map anchor. The live board chain also works before VPE anchors.
      const fromMap = lookup("map", markerFrame) ?? lookup("map", sceneFrame);
      base.target = {
        marker_id: sample.target.marker_id,
        position: goal && fromMap ? point(fromMap, [goal.x, goal.y, goal.z]) : null,
      };
    } else if (!sample.target && sample.armed) {
      const goal = lookup("navigate_target", sceneFrame);
      if (goal) base.target = { marker_id: -1, position: goal.translation.toArray() };
    }
    return base;
  }

  globalThis.resolveSceneSample = resolveSceneSample;
})();
