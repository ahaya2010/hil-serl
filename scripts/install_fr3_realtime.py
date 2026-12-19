#!/usr/bin/env python3
"""Install the approved FR3 RT candidate, preserve OEM boot and configure limits.

Requires --apply and a local administrator authentication. Never reboots or
changes robot, camera, NVIDIA driver or existing OEM package configuration.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import grp
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
OEM_KERNEL = "6.17.0-1032-oem"
RT_KERNEL = "6.8.1-1015-realtime"
RT_VERSION = "6.8.1-1015.16"
PACKAGES = {
    "linux-realtime-headers-6.8.1-1015": RT_VERSION,
    "linux-headers-6.8.1-1015-realtime": RT_VERSION,
    "linux-headers-realtime": RT_VERSION,
    "linux-modules-6.8.1-1015-realtime": RT_VERSION,
    "linux-image-6.8.1-1015-realtime": RT_VERSION,
    "linux-modules-extra-6.8.1-1015-realtime": RT_VERSION,
    "linux-image-realtime": RT_VERSION,
    "rt-tests": "2.5-1",
}
REQUESTS = [f"{name}={PACKAGES[name]}" for name in
            ("linux-image-realtime", "linux-headers-realtime", "rt-tests")]
MARKER = "# Managed by hil-serl install_fr3_realtime.py"
GRUB_DROPIN = Path("/etc/default/grub.d/zz-hilserl-fr3-realtime.cfg")
LIMITS_DROPIN = Path("/etc/security/limits.d/99-hilserl-fr3-realtime.conf")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def grub_entry_id(text, kernel):
    """Use persistent IDs, independent of translated labels or menu ordering."""
    parents, entries = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith(("submenu ", "menuentry ")):
            continue
        tokens = shlex.split(stripped, comments=True)
        if tokens[0] == "submenu":
            parents.extend(token for token in tokens if token.startswith("gnulinux-advanced-"))
        else:
            entries.extend(token for token in tokens if token.startswith(f"gnulinux-{kernel}-advanced-"))
    if len(parents) != 1 or len(entries) != 1:
        raise ValueError(f"Expected one advanced-menu entry for {kernel}; refusing to guess")
    result = f"{parents[0]}>{entries[0]}"
    if not re.fullmatch(r"[A-Za-z0-9_.>\-]+", result):
        raise ValueError("Unexpected characters in GRUB entry IDs")
    return result


def installed_packages():
    text = subprocess.check_output([
        "/usr/bin/dpkg-query", "-W", "-f=${binary:Package}\t${Version}\t${Status}\n",
    ], text=True)
    result = {}
    for line in text.splitlines():
        name, version, status = line.split("\t", 2)
        if status == "install ok installed":
            result[name] = version
    return result


def validate_apt_plan(text, installed):
    """Reject removals, changes to installed packages and unreviewed dependencies."""
    if re.search(r"^Remv\s", text, re.MULTILINE):
        raise ValueError("APT proposed package removal")
    summary = re.search(r"(\d+) upgraded, (\d+) newly installed, (\d+) to remove", text)
    if summary is None or int(summary[1]) or int(summary[3]):
        raise ValueError("APT must propose zero upgrades and zero removals")
    proposed = {}
    for line in text.splitlines():
        if not line.startswith("Inst "):
            continue
        match = re.match(r"Inst (\S+)(?: \[[^\]]+\])? \((\S+)", line)
        if match is None:
            raise ValueError("Could not parse APT installation plan")
        name, version = match.groups()
        name = name.split(":", 1)[0]
        if name not in PACKAGES or version != PACKAGES[name]:
            raise ValueError(f"Unreviewed package or version: {name}={version}")
        if name in installed or f"{name}:amd64" in installed:
            raise ValueError(f"APT proposed replacing installed package {name}")
        proposed[name] = version
    if len(proposed) != int(summary[2]):
        raise ValueError("APT package count does not match the reviewed plan")
    return proposed


def atomic_config(path, contents):
    if path.is_symlink():
        raise ValueError(f"Configuration destination is a symlink: {path}")
    if path.exists() and not path.read_text().startswith(MARKER):
        raise ValueError(f"Preserve unrelated configuration at {path}")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        output.write(contents)
        output.flush()
        os.fsync(output.fileno())
    os.chmod(temporary, 0o644)
    temporary.replace(path)


def apply(operator):
    if os.geteuid() != 0:
        raise PermissionError("Local administrator authentication is required; no changes made")
    account = pwd.getpwnam(operator)
    if account.pw_uid == 0 or platform.machine() != "x86_64":
        raise ValueError("Expected a non-root operator on the reviewed x86_64 workstation")
    if platform.release() != OEM_KERNEL:
        raise ValueError(f"Expected the reviewed running OEM kernel {OEM_KERNEL}")
    if not Path(f"/boot/vmlinuz-{OEM_KERNEL}").is_file():
        raise ValueError("Original OEM boot image is missing")
    lock = open("/run/lock/hilserl-fr3-realtime.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "runs/fr3_bottle" / f"realtime-install-{stamp}-{uuid.uuid4().hex[:6]}"
    directory.mkdir(parents=True, exist_ok=False)
    state = {
        "started_utc": utc_now(), "operator": operator, "running_kernel_before": platform.release(),
        "oem_kernel": OEM_KERNEL, "rt_kernel": RT_KERNEL,
        "installer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "success": False, "reboot_executed": False, "robot_commands_sent": False,
        "nvidia_rt_integration_attempted": False, "stages": [], "backups": [],
    }
    before = installed_packages()
    (directory / "packages-before.json").write_text(json.dumps(before, indent=2) + "\n")
    environment = dict(os.environ, LC_ALL="C", DEBIAN_FRONTEND="noninteractive")

    def command(arguments, label):
        state["stage"] = label
        print(f"[{utc_now()}] {label}", flush=True)
        path = directory / f"{label}.log"
        with path.open("w") as output:
            process = subprocess.run(arguments, env=environment, stdout=output,
                                     stderr=subprocess.STDOUT, text=True, check=False)
        state["stages"].append({"name": label, "returncode": process.returncode, "log": str(path)})
        if process.returncode:
            raise RuntimeError(f"{label} failed with exit {process.returncode}; inspect {path}")
        return path.read_text()

    def backup(path):
        if path.exists():
            destination = directory / "backups" / path.relative_to("/")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            state["backups"].append({"source": str(path), "backup": str(destination),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    try:
        for path in (Path("/etc/default/grub"), Path("/boot/grub/grub.cfg"),
                     Path("/boot/grub/grubenv"), GRUB_DROPIN, LIMITS_DROPIN):
            backup(path)
        original_grub = Path("/boot/grub/grub.cfg").read_text()
        oem_entry = grub_entry_id(original_grub, OEM_KERNEL)
        state["default_grub_entry"] = oem_entry
        # Refresh metadata only; do not run upgrade or autoremove.
        command(["/usr/bin/apt-get", "-o", "APT::Update::Error-Mode=any", "update"], "apt-update")
        apt_options = ["--no-remove", "--no-upgrade", "--no-install-recommends"]
        plan = command(["/usr/bin/apt-get", "-s", *apt_options, "install", *REQUESTS], "apt-simulation")
        state["approved_new_packages"] = validate_apt_plan(plan, before)
        atomic_config(GRUB_DROPIN, MARKER + "\n" +
                      f"GRUB_DEFAULT='{oem_entry}'\nGRUB_TIMEOUT_STYLE=menu\nGRUB_TIMEOUT=10\n"
                      "GRUB_RECORDFAIL_TIMEOUT=10\nGRUB_SAVEDEFAULT=false\n")
        environment_before = command(["/usr/bin/grub-editenv", "/boot/grub/grubenv", "list"], "grubenv-before")
        if any(line.startswith("next_entry=") for line in environment_before.splitlines()):
            command(["/usr/bin/grub-editenv", "/boot/grub/grubenv", "unset", "next_entry"], "clear-one-time-boot")
            state["previous_one_time_boot_cleared"] = True
        # Pin the fallback before any package post-install hook rebuilds GRUB.
        command(["/usr/sbin/update-grub"], "grub-before-install")
        command(["/usr/bin/grub-script-check", "/boot/grub/grub.cfg"], "grub-before-syntax")
        command(["/usr/bin/apt-get", "-y", *apt_options, "install", *REQUESTS], "apt-install")
        try:
            grp.getgrnam("realtime")
        except KeyError:
            command(["/usr/sbin/groupadd", "realtime"], "create-realtime-group")
        command(["/usr/sbin/usermod", "-a", "-G", "realtime", operator], "operator-realtime-group")
        atomic_config(LIMITS_DROPIN, MARKER + "\n"
                      "@realtime soft rtprio 99\n@realtime hard rtprio 99\n"
                      "@realtime soft memlock unlimited\n@realtime hard memlock unlimited\n")
        command(["/usr/sbin/update-grub"], "grub-after-install")
        command(["/usr/bin/grub-script-check", "/boot/grub/grub.cfg"], "grub-after-syntax")
        final_grub = Path("/boot/grub/grub.cfg").read_text()
        if grub_entry_id(final_grub, OEM_KERNEL) != oem_entry:
            raise RuntimeError("Original OEM GRUB ID changed unexpectedly")
        state["rt_grub_entry"] = grub_entry_id(final_grub, RT_KERNEL)
        if f'set default="{oem_entry}"' not in final_grub:
            raise RuntimeError("Generated GRUB default is not pinned to the original OEM kernel")
        if not re.search(r"set timeout_style=menu\s+set timeout=10", final_grub):
            raise RuntimeError("Generated GRUB does not show the reviewed 10-second menu")
        for filename in (f"/boot/vmlinuz-{RT_KERNEL}", f"/boot/initrd.img-{RT_KERNEL}"):
            if not Path(filename).is_file() or Path(filename).stat().st_size == 0:
                raise RuntimeError(f"Missing installed boot artifact: {filename}")
        kernel_config = Path(f"/boot/config-{RT_KERNEL}").read_text().splitlines()
        if "CONFIG_PREEMPT_RT=y" not in kernel_config:
            raise RuntimeError("Installed candidate was not built with PREEMPT_RT")
        after = installed_packages()
        modified = {name: {"before": version, "after": after.get(name)}
                    for name, version in before.items() if after.get(name) != version}
        if modified:
            state["unexpected_existing_package_changes"] = modified
            raise RuntimeError("An installed package changed unexpectedly; inspect audit")
        for name, version in PACKAGES.items():
            if after.get(name) != version:
                raise RuntimeError(f"Package was not installed at the reviewed version: {name}")
        state["new_packages"] = {name: version for name, version in after.items() if name not in before}
        if set(state["new_packages"]) - set(PACKAGES):
            raise RuntimeError("Unexpected new package appeared during installation")
        probe = (
            "import json,os,resource; "
            "print(json.dumps({'uid':os.getuid(),'groups':os.getgroups(),"
            "'rtprio':resource.getrlimit(resource.RLIMIT_RTPRIO),"
            "'memlock':resource.getrlimit(resource.RLIMIT_MEMLOCK)}))"
        )
        limits = command(["/usr/sbin/runuser", "-u", operator, "--", "/usr/bin/python3", "-c", probe], "fresh-session-limits")
        state["fresh_operator_session"] = json.loads(limits)
        if state["fresh_operator_session"]["rtprio"] != [99, 99]:
            raise RuntimeError("A fresh PAM session did not receive real-time priority limits")
        state["running_kernel_after"] = platform.release()
        if state["running_kernel_after"] != OEM_KERNEL:
            raise RuntimeError("Running kernel changed unexpectedly")
        state["success"] = True
        state["trial_boot_and_hardware_acceptance_pending"] = True
        (directory / "packages-after.json").write_text(json.dumps(after, indent=2) + "\n")
        print("Installation and configuration verified; OEM remains the default. No reboot performed.", flush=True)
    except Exception as error:
        state["error"] = str(error)
        print(f"Installation incomplete: {error}", flush=True)
    finally:
        state["finished_utc"] = utc_now()
        (directory / "installation.json").write_text(json.dumps(state, indent=2) + "\n")
        for current, directories, files in os.walk(directory, followlinks=False):
            os.chown(current, account.pw_uid, account.pw_gid)
            for name in files:
                os.chown(Path(current) / name, account.pw_uid, account.pw_gid, follow_symlinks=False)
        print(f"Audit: {directory / 'installation.json'}", flush=True)
        lock.close()
    return 0 if state["success"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        pwd.getpwnam(args.operator)
        if not args.apply:
            process = subprocess.run([
                "/usr/bin/apt-get", "-s", "--no-remove", "--no-upgrade", "--no-install-recommends",
                "install", *REQUESTS,
            ], text=True, capture_output=True, env=dict(os.environ, LC_ALL="C"), check=False)
            if process.returncode:
                raise RuntimeError(process.stderr or process.stdout)
            proposed = validate_apt_plan(process.stdout, installed_packages())
            print(json.dumps({"mode": "dry_run", "new_packages": proposed,
                              "default_kernel_to_preserve": OEM_KERNEL, "reboot": False}, indent=2))
            return 0
        return apply(args.operator)
    except (ValueError, KeyError, PermissionError, OSError, RuntimeError) as error:
        print(f"install_fr3_realtime: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
