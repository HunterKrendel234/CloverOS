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

copy_unit() {
    local name="$1"
    install -D -m 0644 "$REPO_ROOT/system/${name}.service" "$ROOTFS/etc/systemd/system/${name}.service"
}

install -d "$ROOTFS/etc/clover" "$ROOTFS/usr/share/clover" "$ROOTFS/usr/local/sbin" \
    "$ROOTFS/usr/local/bin" "$ROOTFS/home/clover/clever-show" "$ROOTFS/var/www/clover"
install -D -m 0644 "$REPO_ROOT/system/etc/clover/autocalib.yaml" "$ROOTFS/etc/clover/autocalib.yaml"
install -D -m 0644 "$REPO_ROOT/system/etc/apt/apt.conf.d/99clover-no-periodic-updates" \
    "$ROOTFS/etc/apt/apt.conf.d/99clover-no-periodic-updates"
# Keep the writable boot config and recovery template on the same Wi-Fi defaults.
install -D -m 0644 "$REPO_ROOT/system/clover-wifi.ini" "$ROOTFS/boot/firmware/clover-wifi.ini"
install -D -m 0644 "$REPO_ROOT/system/clover-wifi.ini" "$ROOTFS/usr/share/clover/clover-wifi.ini"
install -D -m 0755 "$REPO_ROOT/system/clover-wifi-manager.py" "$ROOTFS/usr/local/sbin/clover-wifi-manager.py"
install -D -m 0755 "$REPO_ROOT/system/clover-show" "$ROOTFS/usr/local/bin/clover-show"
for helper in "$REPO_ROOT"/system/bin/*; do
    [[ -f $helper ]] || continue
    install -D -m 0755 "$helper" "$ROOTFS/usr/local/bin/$(basename "$helper")"
done
image_version="${RELEASE_TAG:-v1.0.0}"
printf '%s\n' "$image_version" > "$ROOTFS/etc/clover-version"
printf '%s\n' "$image_version" > "$ROOTFS/usr/share/clover/version"
install -D -m 0644 "$REPO_ROOT/ws/src/clover_show/config/client.ini" "$ROOTFS/home/clover/clever-show/client.ini"
install -D -m 0644 "$REPO_ROOT/system/nginx/clover.conf" "$ROOTFS/etc/nginx/sites-available/clover"
rsync -a --delete "$REPO_ROOT/ws/src/clover_web/www/" "$ROOTFS/var/www/clover/"
mkdir -p "$ROOTFS/var/www/clover/docs"
rsync -a --delete "$WORK_DIR/docs-site/" "$ROOTFS/var/www/clover/docs/"

ln -sfn /boot/firmware/clover-wifi.ini "$ROOTFS/etc/clover/wifi.ini"
ln -sfn /etc/nginx/sites-available/clover "$ROOTFS/etc/nginx/sites-enabled/clover"
rm -f "$ROOTFS/etc/nginx/sites-enabled/default"
install -D -m 0755 "$REPO_ROOT/system/clover-growroot" "$ROOTFS/usr/local/sbin/clover-growroot"
for unit in pigpiod clover-led clover-growroot clover-wifi clover clover-log-archive clover-web-backend clover-web clover-ttyd clover-autocalib clover-show; do
    copy_unit "$unit"
done

cat > "$ROOTFS/etc/systemd/zram-generator.conf" <<'EOF'
[zram0]
zram-size = ram / 2
compression-algorithm = zstd
EOF

# Reserve PL011 UART0 (GPIO 14/15) for PX4 and keep the serial console off it.
config="$ROOTFS/boot/firmware/config.txt"
touch "$config"
if ! grep -qF '# CloverOS hardware interfaces' "$config"; then
    cat >> "$config" <<'EOF'

# CloverOS hardware interfaces
[all]
enable_uart=1
dtoverlay=disable-bt
dtparam=i2c_arm=on
dtparam=spi=on
# GPIO21 uses PCM for WS281x. Keep the kernel I2S controller disabled.
dtparam=i2s=off
camera_auto_detect=1
EOF
fi
cmdline="$ROOTFS/boot/firmware/cmdline.txt"
if [[ -f $cmdline ]]; then
    sed -E -i ':serial; s/(^|[[:space:]])console=(serial0|ttyAMA0|ttyS0)(,[^[:space:]]*)?([[:space:]]|$)/ /g; t serial; s/[[:space:]]+/ /g; s/^ //; s/ $//' "$cmdline"
fi

if ! chroot "$ROOTFS" /usr/bin/getent passwd clover >/dev/null; then
    chroot "$ROOTFS" /usr/sbin/useradd --create-home --shell /bin/bash clover
fi
# Load the firmware mailbox driver on kernels that ship it as a module.
install -d "$ROOTFS/etc/modules-load.d"
printf 'vcio\n' > "$ROOTFS/etc/modules-load.d/clover-led.conf"
rm -f "$ROOTFS/etc/udev/rules.d/99-clover-led.rules"
for group in netdev sudo dialout i2c spi gpio video systemd-journal adm; do
    chroot "$ROOTFS" /usr/bin/getent group "$group" >/dev/null || chroot "$ROOTFS" /usr/sbin/groupadd --system "$group"
    chroot "$ROOTFS" /usr/sbin/usermod -aG "$group" clover
done
cp -a --update=none "$ROOTFS/etc/skel/." "$ROOTFS/home/clover/"
cat >> "$ROOTFS/home/clover/.bashrc" <<'EOF'
source /opt/ros/jazzy/setup.bash
source /home/clover/clover_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/clover/clover_ws/install/clover_bringup/share/clover_bringup/config/cyclonedds.xml
EOF
printf 'clover\n' > "$ROOTFS/etc/hostname"
sed -i '/^127\.0\.1\.1[[:space:]]/d' "$ROOTFS/etc/hosts"
printf '127.0.1.1 clover\n' >> "$ROOTFS/etc/hosts"
install -d "$ROOTFS/etc/cloud/cloud.cfg.d" "$ROOTFS/etc/netplan" "$ROOTFS/etc/ssh/sshd_config.d"
printf 'preserve_hostname: true\nmanage_etc_hosts: false\nssh_pwauth: true\nnetwork: {config: disabled}\ngrowpart: {mode: off}\nresize_rootfs: false\n' > "$ROOTFS/etc/cloud/cloud.cfg.d/99-clover.cfg"
printf 'PasswordAuthentication yes\nKbdInteractiveAuthentication yes\n' > "$ROOTFS/etc/ssh/sshd_config.d/00-clover-ssh.conf"
rm -f "$ROOTFS/etc/ssh/sshd_config.d/50-cloud-init.conf" "$ROOTFS/etc/ssh/sshd_config.d/60-cloudimg-settings.conf"
printf 'network:\n  version: 2\n  renderer: NetworkManager\n' > "$ROOTFS/etc/netplan/99-clover.yaml"
chmod 600 "$ROOTFS/etc/netplan/99-clover.yaml"
printf 'clover:clover\n' | chroot "$ROOTFS" /usr/sbin/chpasswd
printf 'clover ALL=(ALL) NOPASSWD:ALL\n' > "$ROOTFS/etc/sudoers.d/90-clover"
chmod 0440 "$ROOTFS/etc/sudoers.d/90-clover"
ln -sfn /home/clover/clover_ws/install/clover_bringup/share/clover_bringup/maps "$ROOTFS/home/clover/maps"
ln -sfn /home/clover/clover_ws/install/clover_bringup/share/clover_bringup/examples "$ROOTFS/home/clover/examples"
ln -sfn /home/clover/clover_ws/install/clover_bringup/share/clover_bringup/config/clover.yaml "$ROOTFS/home/clover/clover.yaml"
ln -sfn /home/clover/clover_ws/install/clover_bringup/share/clover_bringup/camera_info "$ROOTFS/home/clover/camera_info"
install -d "$ROOTFS/home/clover/catkin_ws/src/clover/aruco_pose"
ln -sfn /home/clover/maps "$ROOTFS/home/clover/catkin_ws/src/clover/aruco_pose/map"
cat > "$ROOTFS/usr/lib/python3/dist-packages/clover_compat.pth" <<'EOF'
/home/clover/clover_ws/install/clover_compat/lib/python3.12/site-packages
import clover_compat_runtime._autoload
EOF
chroot "$ROOTFS" /usr/bin/chown -R clover:clover /home/clover
chroot "$ROOTFS" /usr/sbin/runuser -u clover -- /usr/bin/python3 -c 'import pigpio'

systemctl --root="$ROOTFS" enable clover-growroot.service avahi-daemon.service NetworkManager.service chrony.service \
    pigpiod.service clover-wifi.service clover.service clover-led.service clover-web-backend.service clover-web.service clover-ttyd.service clover-autocalib.service
systemctl --root="$ROOTFS" disable clover-show.service nginx.service 2>/dev/null || true
systemctl --root="$ROOTFS" mask ttyd.service serial-getty@ttyAMA0.service serial-getty@ttyS0.service
# Keep package maintenance manual so it cannot compete with the flight stack.
systemctl --root="$ROOTFS" disable apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service 2>/dev/null || true
systemctl --root="$ROOTFS" mask apt-daily.timer apt-daily-upgrade.timer \
    apt-daily.service apt-daily-upgrade.service unattended-upgrades.service
chroot "$ROOTFS" /usr/sbin/nginx -t
# Use the installed routes on a temporary loopback listener for the HTTP smoke test.
sed -e 's/listen 80 default_server;/listen 127.0.0.1:18080 default_server;/' \
    -e '/listen \[::\]:80 default_server;/d' \
    "$ROOTFS/etc/nginx/sites-available/clover" > "$ROOTFS/tmp/clover-nginx-site.conf"
cat > "$ROOTFS/tmp/clover-nginx-test.conf" <<'EOF'
pid /tmp/clover-nginx-test.pid;
events {}
http {
    include /etc/nginx/mime.types;
    include /tmp/clover-nginx-site.conf;
}
EOF
(
    chroot "$ROOTFS" /usr/sbin/nginx -c /tmp/clover-nginx-test.conf -g 'daemon off;' &
    nginx_pid=$!
    trap 'kill "$nginx_pid" 2>/dev/null || true; wait "$nginx_pid" || true' EXIT
    for route in /docs /docs/ru/ /docs/en/ /docs/ru/search_index.json /docs/en/search_index.json \
        /docs/gitbook/style.css /docs/gitbook/gitbook.js /docs-new /docs-new/ /docs-new/programming.html \
        /docs-new/docs.css /docs-new/docs.js /docs-new/docs-search.js /vendor/three.min.js /vendor/OrbitControls.js; do
        curl --fail --silent --show-error --location --retry 5 --retry-connrefused \
            --retry-delay 1 --max-time 10 --output /dev/null "http://127.0.0.1:18080$route"
    done
    [[ $(curl --silent --output /dev/null --write-out '%{http_code}' \
        http://127.0.0.1:18080/docs/this-page-does-not-exist.html) == 404 ]]
    [[ $(curl --silent --output /dev/null --write-out '%{http_code}' \
        http://127.0.0.1:18080/docs-new/this-page-does-not-exist.html) == 404 ]]
)
log 'Validated installed nginx routes for both languages, offline search, and Three.js.'
CLOVER_TEST_ROOT="$ROOTFS" expect <<'EOF'
set timeout 20
spawn chroot $env(CLOVER_TEST_ROOT) /usr/sbin/runuser -u nobody -- /usr/bin/su --login clover
expect {
    "Password:" { send "clover\r" }
    timeout { exit 1 }
    eof { exit 1 }
}
expect {
    -re {clover@[^\r\n]*\$ ?} {}
    timeout { exit 1 }
    eof { exit 1 }
}
send {test "$(id -un)" = clover && test "$ROS_DISTRO" = jazzy && [[ "$AMENT_PREFIX_PATH" == *clover_ws/install* ]] && printf 'AUTH_%s\n' OK}
send "\r"
expect {
    "AUTH_OK" { send "exit\r" }
    timeout { exit 1 }
    eof { exit 1 }
}
expect eof
EOF
log 'Installed offline UI/docs, Clover system files, boot interfaces, user access, and systemd defaults.'
