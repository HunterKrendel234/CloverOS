#!/usr/bin/env bash
set -Eeuo pipefail

log() { printf '[image-builder] %s\n' "$*"; }
WORK_DIR="${IMAGE_BUILDER_WORK_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/clover-image-builder}"
STATE_FILE="${WORK_DIR}/state.env"
HOST_ARCH="$(uname -m)"
case "$HOST_ARCH" in
    aarch64|arm64|x86_64) ;;
    *) log "Unsupported image builder host architecture: ${HOST_ARCH}" >&2; exit 1 ;;
esac
[[ -r $STATE_FILE ]] || { log "Missing image state: $STATE_FILE" >&2; exit 1; }
# shellcheck disable=SC1090
source "$STATE_FILE"
[[ ${EUID} -eq 0 ]] || { log 'Run this stage as root.' >&2; exit 1; }

# Use host tools even when the target chroot is emulated with QEMU.
for tool in unshare ip mount; do
    command -v "$tool" >/dev/null || {
        log "Missing host tool: $tool (install util-linux, iproute2 and mount)." >&2
        exit 1
    }
done

workspace="$ROOTFS/home/clover/clover_ws"
mkdir -p "$workspace"
rsync -a --delete "$REPO_ROOT/ws/" "$workspace/"

log "Resolving ROS dependencies and compiling the complete Clover workspace for arm64 on ${HOST_ARCH}."
chroot "$ROOTFS" /bin/bash -lc '
    set -eo pipefail
    # ROS setup scripts reference environment variables that are unset in a
    # fresh login shell; source them before enabling Bash nounset checks.
    source /opt/ros/jazzy/setup.bash
    set -u
    if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then rosdep init; fi
    rosdep update --rosdistro jazzy
    cd /home/clover/clover_ws
    rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
    colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
'

# A chroot alone shares the runner network. Keep downloads online and run
# only the graph test with loopback. A private mount hides the host sysfs
# bind from stage 01 without changing mounts used by later image stages.
log 'Running check_graph.py --mavros in a loopback-only network namespace.'
unshare --net --mount --propagation private --fork --kill-child=TERM \
    /bin/bash -es -- "$ROOTFS" <<'GRAPH_HOST'
ip link set dev lo up
mount -t sysfs -o ro,nosuid,nodev,noexec sysfs "$1/sys"
exec chroot "$1" /bin/bash -lc '
    set -eo pipefail
    source /opt/ros/jazzy/setup.bash
    cd /home/clover/clover_ws
    source install/setup.bash
    unset PYTHONOPTIMIZE
    ROS_DOMAIN_ID=57 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
        CYCLONEDDS_URI=file:///home/clover/clover_ws/install/clover_bringup/share/clover_bringup/config/cyclonedds.xml \
        python3 src/clover_bringup/tests/check_graph.py --mavros
    rm -rf build log
'
GRAPH_HOST

log 'Installing Raspberry Pi-only Python dependencies from the repository hardware requirement lists.'
pip_requirements_host="$REPO_ROOT/system/peripherals-pip.txt"
pip_requirements_chroot='/tmp/clover-peripherals-pip.txt'
hardware_requirements_chroot='/home/clover/clover_ws/src/clover_peripherals/requirements-hardware.txt'
[[ -f $pip_requirements_host ]] || { log "Missing pip requirements file: $pip_requirements_host" >&2; exit 1; }
install -D -m 0644 "$pip_requirements_host" "$ROOTFS$pip_requirements_chroot"
chroot "$ROOTFS" /usr/bin/test -f "$pip_requirements_chroot" || { log "Pip requirements file is missing in chroot: $pip_requirements_chroot" >&2; exit 1; }
chroot "$ROOTFS" /usr/bin/test -f "$hardware_requirements_chroot" || { log "Nested pip requirements file is missing in chroot: $hardware_requirements_chroot" >&2; exit 1; }
chroot "$ROOTFS" /usr/bin/python3 -m pip install --break-system-packages --no-cache-dir -r "$pip_requirements_chroot"
rm -f -- "$ROOTFS$pip_requirements_chroot"
log 'Workspace build and hardware Python dependency installation finished.'

# CI builds the book as its ordinary host user before mounting the image.
# Local builders can use a host with Node.js 22+ and npm.
if [[ ! -s $DOCS_SITE/ru/search_index.json || ! -s $DOCS_SITE/en/search_index.json ]]; then
    bash "$REPO_ROOT/image_builder/build-docs.sh" "$DOCS_SITE"
fi
