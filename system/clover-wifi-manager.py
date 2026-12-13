#!/usr/bin/env python3
"""Configure NetworkManager in client mode or a recoverable Clover hotspot."""

from __future__ import annotations

import argparse
import configparser
import logging
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


LOG = logging.getLogger("clover-wifi-manager")
AP_PROFILE = "clover-hotspot"
CLIENT_PROFILE = "clover-client"
DEFAULT_HOSTNAME = "clover"


def run(command: list[str], timeout: float = 20.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    LOG.debug("Running: %s", " ".join(command[:3]))
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"command failed: {command[0]}")
    return result


def run_optional(command: list[str], warning: str) -> None:
    try:
        result = run(command, check=False)
        if result.returncode == 0:
            return
        detail = result.stderr.strip() or result.stdout.strip() or f"exit status {result.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        detail = str(exc)
    LOG.warning("%s: %s", warning, detail)


def configure_broadcast_route(interface: str) -> None:
    run_optional(
        ["ip", "route", "replace", "255.255.255.255/32", "dev", interface],
        f"Could not configure limited broadcast route on {interface}",
    )


def ensure_config(config_path: Path, boot_config: Path, template: Path) -> Path:
    boot_config.parent.mkdir(parents=True, exist_ok=True)
    if not boot_config.exists():
        source = config_path if config_path.is_file() else template
        if source.is_file():
            boot_config.write_bytes(source.read_bytes())
        else:
            boot_config.write_text("[wifi]\nssid=\npsk=\n", encoding="utf-8")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.resolve(strict=False) != boot_config.resolve(strict=False):
        if config_path.is_symlink() or config_path.exists():
            config_path.unlink()
        config_path.symlink_to(boot_config)
    return boot_config


def read_wifi_config(path: Path) -> tuple[str, str, str]:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")
    return (
        parser.get("wifi", "ssid", fallback="").strip(),
        parser.get("wifi", "psk", fallback="").strip(),
        parser.get("wifi", "ap_psk", fallback="cloverwifi").strip() or "cloverwifi",
    )


def read_credentials(path: Path) -> tuple[str, str]:
    """Backward-compatible credentials helper for existing local automation."""
    ssid, psk, _ap_psk = read_wifi_config(path)
    return ssid, psk


def client_hostname(value: str) -> str:
    value = value.strip()
    if not value:
        return DEFAULT_HOSTNAME
    name = value.lower()
    if (value.isascii() and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", name)
            and not re.fullmatch(r"localhost|[0-9]+|0x[0-9a-f]+", name)):
        return name
    LOG.warning("Invalid [wifi] client_hostname %r; using %s", value, DEFAULT_HOSTNAME)
    return DEFAULT_HOSTNAME


def update_hosts(path: Path, hostname: str) -> None:
    path = path.resolve()
    current = path.read_text(encoding="utf-8", errors="surrogateescape")
    updated, count = re.subn(
        r"(?m)^([ \t]*127\.0\.1\.1)(?=[ \t#]|$)(?:([ \t]+)[^ \t#\r\n]+)?",
        lambda match: f"{match[1]}{match[2] or ' '}{hostname}",
        current,
    )
    if count == 0:
        separator = "\n" if current and not current.endswith("\n") else ""
        updated = f"{current}{separator}127.0.1.1 {hostname}\n"
    if updated == current:
        return

    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".hosts-", delete=False) as file:
        staged = Path(file.name)
    try:
        staged.write_text(updated, encoding="utf-8", errors="surrogateescape")
        staged.chmod(path.stat().st_mode & 0o777)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def apply_client_hostname(hostname: str) -> None:
    previous = socket.gethostname()
    run(["hostnamectl", "--static", "--transient", "set-hostname", hostname])
    update_hosts(Path("/etc/hosts"), hostname)
    if previous != hostname:
        run_optional(["systemctl", "try-restart", "avahi-daemon.service"], "Could not refresh mDNS hostname")


def wifi_interface() -> str:
    result = run(["nmcli", "-t", "-f", "DEVICE,TYPE", "device", "status"])
    for line in result.stdout.splitlines():
        device, separator, kind = line.partition(":")
        if separator and kind.strip() == "wifi" and device.strip() != "--":
            return device.strip()
    raise RuntimeError("NetworkManager reports no Wi-Fi interface")


def profile_exists(name: str) -> bool:
    return name in run(["nmcli", "-t", "-f", "NAME", "connection", "show"], check=False).stdout.splitlines()


def ensure_ap_profile(interface: str, suffix: str, ap_psk: str = "cloverwifi") -> None:
    if len(ap_psk) < 8:
        raise ValueError("AP password must contain at least 8 characters")
    if not profile_exists(AP_PROFILE):
        run(["nmcli", "connection", "add", "type", "wifi", "ifname", interface, "con-name", AP_PROFILE, "ssid", f"clover-{suffix}", "autoconnect", "no"])
    run([
        "nmcli", "connection", "modify", AP_PROFILE,
        "connection.interface-name", interface,
        "connection.autoconnect", "yes",
        "802-11-wireless.mode", "ap",
        "802-11-wireless.ssid", f"clover-{suffix}",
        "802-11-wireless.band", "bg",
        "802-11-wireless.channel", "6",
        "wifi-sec.key-mgmt", "wpa-psk",
        "wifi-sec.psk", ap_psk,
        "ipv4.method", "shared",
        "ipv4.addresses", "192.168.11.1/24",
        "ipv6.method", "ignore",
    ])
    if profile_exists(CLIENT_PROFILE):
        run(["nmcli", "connection", "modify", CLIENT_PROFILE, "connection.autoconnect", "no"])


def serial_suffix(interface: str) -> str:
    serial_file = Path("/proc/device-tree/serial-number")
    if serial_file.exists():
        serial = serial_file.read_bytes().decode("ascii", errors="ignore").strip("\x00\n ")
        hexchars = "".join(re.findall(r"[0-9a-fA-F]", serial))
        if hexchars:
            return hexchars[-4:].upper().zfill(4)
    try:
        mac = run(["nmcli", "-g", "GENERAL.HWADDR", "device", "show", interface], check=False).stdout.strip()
        hexchars = "".join(re.findall(r"[0-9a-fA-F]", mac))
        if hexchars:
            return hexchars[-4:].upper()
    except (OSError, subprocess.SubprocessError):
        pass
    return "ap"


def start_ap(interface: str, ap_psk: str = "cloverwifi") -> None:
    suffix = serial_suffix(interface)
    ensure_ap_profile(interface, suffix, ap_psk)
    run_optional(
        ["nmcli", "connection", "modify", AP_PROFILE, "802-11-wireless.ap-isolation", "no"],
        "Could not disable hotspot client isolation",
    )
    run(["nmcli", "--wait", "20", "connection", "up", AP_PROFILE, "ifname", interface], timeout=23.0)
    configure_broadcast_route(interface)
    LOG.info("Clover hotspot active as clover-%s at 192.168.11.1/24", suffix)


def start_client(interface: str, ssid: str, psk: str, hostname: str = DEFAULT_HOSTNAME) -> bool:
    try:
        if not profile_exists(CLIENT_PROFILE):
            run(["nmcli", "connection", "add", "type", "wifi", "ifname", interface, "con-name", CLIENT_PROFILE, "ssid", ssid, "autoconnect", "no"])
        run([
            "nmcli", "connection", "modify", CLIENT_PROFILE,
            "connection.interface-name", interface,
            "connection.autoconnect", "yes",
            "802-11-wireless.mode", "infrastructure",
            "802-11-wireless.ssid", ssid,
            "wifi-sec.key-mgmt", "wpa-psk",
            "wifi-sec.psk", psk,
            "ipv4.method", "auto",
            "ipv4.dhcp-fqdn", "",
            "ipv4.dhcp-hostname", hostname,
            "ipv4.dhcp-send-hostname", "yes",
            "ipv6.method", "auto",
            "ipv6.dhcp-hostname", hostname,
            "ipv6.dhcp-send-hostname", "yes",
        ])
        if profile_exists(AP_PROFILE):
            run(["nmcli", "connection", "modify", AP_PROFILE, "connection.autoconnect", "no"])
        run(["nmcli", "--wait", "30", "connection", "up", CLIENT_PROFILE, "ifname", interface], timeout=30.0)
        active = run(["nmcli", "-t", "-f", "NAME,DEVICE", "connection", "show", "--active"]).stdout
        if any(line == f"{CLIENT_PROFILE}:{interface}" for line in active.splitlines()):
            configure_broadcast_route(interface)
            return True
        LOG.warning("NetworkManager did not report the configured Wi-Fi profile as active")
        return False
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        LOG.warning("Wi-Fi client connection failed within 30 seconds: %s", exc)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/etc/clover/wifi.ini"))
    parser.add_argument("--boot-config", type=Path, default=Path("/boot/firmware/clover-wifi.ini"))
    parser.add_argument("--template", type=Path, default=Path("/usr/share/clover/clover-wifi.ini"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config_path = ensure_config(args.config, args.boot_config, args.template)
        ssid, psk, ap_psk = read_wifi_config(config_path)
        run(["rfkill", "unblock", "wifi"])
        config = configparser.ConfigParser(interpolation=None)
        config.read(config_path, encoding="utf-8")
        country = config.get("wifi", "country", fallback="00").upper()
        if not re.fullmatch(r"[A-Z]{2}|00", country):
            raise ValueError("country must be an ISO two-letter code or 00")
        run(["iw", "reg", "set", country])
        run(["nmcli", "radio", "wifi", "on"])
        interface = wifi_interface()
        run(["nmcli", "device", "set", interface, "managed", "yes"])
        if ssid and psk:
            hostname = client_hostname(config.get("wifi", "client_hostname", fallback=""))
            if start_client(interface, ssid, psk, hostname):
                apply_client_hostname(hostname)
                LOG.info("Connected to configured Wi-Fi network %r as %s", ssid, hostname)
                return 0
        if bool(ssid) != bool(psk):
            LOG.warning("SSID and PSK must both be set; using Clover hotspot mode")
        start_ap(interface, ap_psk)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, configparser.Error) as exc:
        LOG.error("Could not configure Wi-Fi: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
