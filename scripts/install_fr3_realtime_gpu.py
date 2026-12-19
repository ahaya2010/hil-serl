#!/usr/bin/env python3
"""Install a verified RT/NVIDIA trial bundle; retain OEM fallback, never reboot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import install_fr3_realtime as kernel


OEM = "6.17.0-1033-oem"
RT = kernel.RT_KERNEL
DRIVER = "595.99.02"
MODULES = ("nvidia", "nvidia-modeset", "nvidia-drm", "nvidia-uvm")
DEST = Path(f"/lib/modules/{RT}/updates/hilserl-nvidia")
HOOK = Path("/etc/initramfs-tools/hooks/hilserl-rt-nvidia")
MENU = Path("/etc/grub.d/42_hilserl_rt_nvidia")
GRUB = Path("/boot/grub/grub.cfg")
INITRD = Path(f"/boot/initrd.img-{RT}")
BACKUP = Path("/var/backups/hilserl-rt-gpu-20261020")
MARKER = "# Managed by hil-serl install_fr3_realtime_gpu.py"
TRIAL_ID = "hilserl-rt-nvidia-trial-20261020"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def run(args):
    print("+", shlex.join(map(str, args)), flush=True)
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, LC_ALL="C"), check=False)
    if result.returncode:
        raise RuntimeError(result.stdout[-10000:])
    return result.stdout


def bundle_file(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError("Bundle path is missing or escapes its directory")
    return path


def verify_bundle(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("schema") != "fr3-rt-gpu-trial-v1" or
            manifest.get("oem_kernel") != OEM or manifest.get("rt_kernel") != RT or
            manifest.get("driver") != DRIVER or not manifest.get("experimental_rt_driver")):
        raise ValueError("Unexpected bundle deployment or compatibility status")
    if digest(Path(kernel.__file__)) != manifest["kernel_installer_sha256"]:
        raise ValueError("Kernel installer changed after bundle preparation")
    packages = manifest["packages"]
    if len(packages) != len(kernel.PACKAGES) or {
        item["name"]: item["version"] for item in packages
    } != kernel.PACKAGES:
        raise ValueError("Package set differs from the reviewed eight-package plan")
    for item in packages:
        path = bundle_file(directory, item["file"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Package checksum mismatch: {item['name']}")
        actual = run(["dpkg-deb", "-f", str(path), "Package", "Version"])
        fields = dict(line.split(": ", 1) for line in actual.splitlines())
        if fields != {"Package": item["name"], "Version": item["version"]}:
            raise ValueError("Package metadata mismatch")
    if set(manifest["modules"]) != set(MODULES):
        raise ValueError("Incomplete NVIDIA module set")
    for name, item in manifest["modules"].items():
        path = bundle_file(directory, item["file"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Module checksum mismatch: {name}")
        if run(["modinfo", "-F", "version", str(path)]).strip() != DRIVER:
            raise ValueError("NVIDIA module version mismatch")
        if not run(["modinfo", "-F", "vermagic", str(path)]).startswith(RT + " "):
            raise ValueError("NVIDIA module targets a different kernel")
        if run(["modinfo", "-F", "license", str(path)]).strip() != "Dual MIT/GPL":
            raise ValueError("Expected NVIDIA open kernel modules")
    return manifest


def trial_entry(text):
    lines = text.splitlines()
    matches = [
        i for i, line in enumerate(lines)
        if line.lstrip().startswith("menuentry ") and
        any(token.startswith(f"gnulinux-{RT}-advanced-") for token in shlex.split(line))
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one normal RT boot entry")
    index = matches[0]
    indent = re.match(r"\s*", lines[index]).group()
    stop = next(i for i in range(index + 1, len(lines)) if lines[i] == indent + "}")
    entry = "\n".join(line[len(indent):] for line in lines[index:stop + 1])
    old_id = next(token for token in shlex.split(lines[index])
                  if token.startswith(f"gnulinux-{RT}-advanced-"))
    entry = re.sub(r"^menuentry\s+'[^']*'",
                   f"menuentry 'Ubuntu RT NVIDIA trial ({RT})'", entry)
    entry = entry.replace(old_id, TRIAL_ID)
    if f"vmlinuz-{RT}" not in entry or f"initrd.img-{RT}" not in entry:
        raise ValueError("RT entry uses unexpected boot artifacts")
    return re.sub(r"(?m)^(\s*linux\s+.*)$",
                  r"\1 nvidia_drm.modeset=1 nvidia_drm.fbdev=1", entry) + "\n"


def rollback_display():
    if os.uname().release != OEM or not (BACKUP / "ready").is_file():
        raise RuntimeError("Rollback requires OEM boot and a completed display backup")
    for path in (HOOK, MENU):
        if path.exists():
            if MARKER not in path.read_text():
                raise RuntimeError(f"Refusing to remove unrelated configuration: {path}")
            path.unlink()
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copy2(BACKUP / "initrd.img", INITRD)
    shutil.copy2(BACKUP / "grub.cfg", GRUB)
    run(["depmod", "-a", RT])
    run(["grub-editenv", "/boot/grub/grubenv", "unset", "next_entry"])
    print("RT display trial removed; RT packages retained and OEM remains default.")


def apply(directory, manifest, operator, trial_next_boot):
    if os.uname().release != OEM:
        raise RuntimeError(f"Install from the known working {OEM} kernel")
    if any(path.exists() for path in (DEST, HOOK, MENU, BACKUP)):
        raise RuntimeError("Trial paths already exist; inspect the previous attempt first")
    if "disabled" not in run(["mokutil", "--sb-state"]).lower():
        raise RuntimeError("This unsigned local module trial requires Secure Boot disabled")
    loaded = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()
    if not loaded or any(version.strip() != DRIVER for version in loaded):
        raise RuntimeError("Loaded NVIDIA driver changed since preparation")
    installed = kernel.installed_packages()
    if any(name in installed for name in kernel.PACKAGES):
        raise RuntimeError("RT packages already or partly installed; inspect before repeating")
    plan = run(["apt-get", "-s", "--no-remove", "--no-upgrade", "--no-install-recommends",
                "install", *kernel.REQUESTS])
    kernel.validate_apt_plan(plan, installed)

    # Seed only verified archives; APT still validates and simulates its own plan.
    for item in manifest["packages"]:
        source = bundle_file(directory, item["file"])
        target = Path("/var/cache/apt/archives") / source.name
        if target.exists() and digest(target) != item["sha256"]:
            raise RuntimeError("An existing APT cache file has a different checksum")
        if not target.exists():
            shutil.copyfile(source, target)
            target.chmod(0o644)
    protected = [
        Path(f"/boot/vmlinuz-{OEM}"), Path(f"/boot/initrd.img-{OEM}"),
        Path(run(["modinfo", "-k", OEM, "-F", "filename", "nvidia"]).strip()),
    ]
    hashes = {str(path): digest(path) for path in protected}
    kernel.OEM_KERNEL = OEM
    if kernel.apply(operator):
        raise RuntimeError("Kernel installation failed; inspect its audit before continuing")
    if any(digest(Path(path)) != value for path, value in hashes.items()):
        raise RuntimeError("Protected OEM boot/driver artifact changed during kernel installation")

    entry = trial_entry(GRUB.read_text())
    BACKUP.mkdir(mode=0o700)
    shutil.copy2(INITRD, BACKUP / "initrd.img")
    shutil.copy2(GRUB, BACKUP / "grub.cfg")
    (BACKUP / "protected.json").write_text(json.dumps(hashes, indent=2))
    (BACKUP / "ready").touch()
    try:
        DEST.mkdir(parents=True)
        for name, item in manifest["modules"].items():
            target = DEST / f"{name}.ko"
            shutil.copyfile(bundle_file(directory, item["file"]), target)
            target.chmod(0o644)
        HOOK.write_text(
            "#!/bin/sh\n" + MARKER + "\nset -eu\n"
            'case "${1:-}" in prereqs) exit 0 ;; esac\n'
            f'[ "${{version:-}}" = "{RT}" ] || exit 0\n'
            ". /usr/share/initramfs-tools/hook-functions\n"
            "force_load nvidia\nforce_load nvidia_modeset\n"
            "force_load nvidia_drm modeset=1 fbdev=1\nmanual_add_modules nvidia_uvm\n"
        )
        HOOK.chmod(0o755)
        MENU.write_text("#!/bin/sh\n" + MARKER + "\ncat <<'HILSERL_RT_ENTRY'\n" +
                        entry + "HILSERL_RT_ENTRY\n")
        MENU.chmod(0o755)
        run(["depmod", "-a", RT])
        run(["update-initramfs", "-u", "-k", RT])
        run(["update-grub"])
        run(["grub-script-check", str(GRUB)])
        for name in MODULES:
            resolved = Path(run(["modinfo", "-k", RT, "-F", "filename", name]).strip())
            if resolved.resolve() != (DEST / f"{name}.ko").resolve():
                raise RuntimeError(f"Module resolves outside the trial directory: {name}")
        contents = run(["lsinitramfs", str(INITRD)])
        if any(f"hilserl-nvidia/{name}.ko" not in contents for name in MODULES):
            raise RuntimeError("RT initramfs lacks a required NVIDIA module")
        default_id = kernel.grub_entry_id(GRUB.read_text(), OEM)
        if f'set default="{default_id}"' not in GRUB.read_text():
            raise RuntimeError("OEM default boot was not preserved")
        if any(digest(Path(path)) != value for path, value in hashes.items()):
            raise RuntimeError("Protected OEM artifact changed")
        if trial_next_boot:
            run(["grub-reboot", TRIAL_ID])
            if f"next_entry={TRIAL_ID}" not in run(["grub-editenv", "/boot/grub/grubenv", "list"]):
                raise RuntimeError("One-time RT boot was not recorded")
        result = {"status": "installed-awaiting-reboot", "rt_kernel": RT, "driver": DRIVER,
                  "oem_default": OEM, "one_time_trial_selected": trial_next_boot,
                  "experimental_rt_driver": True, "reboot_executed": False,
                  "robot_commands_sent": False, "backup": str(BACKUP)}
        (directory / "installation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    except BaseException:
        rollback_display()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--operator", default=os.environ.get("SUDO_USER", ""))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--trial-next-boot", action="store_true")
    args = parser.parse_args()
    if args.apply and args.rollback:
        parser.error("Choose installation or rollback")
    if (args.apply or args.rollback) and os.geteuid() != 0:
        parser.error("Requires administrator execution in a local terminal")
    if args.rollback:
        rollback_display()
        return
    if args.bundle is None:
        parser.error("--bundle is required")
    manifest = verify_bundle(args.bundle.resolve())
    if args.apply:
        if not args.operator:
            parser.error("--operator is required")
        apply(args.bundle.resolve(), manifest, args.operator, args.trial_next_boot)
    else:
        print(json.dumps({"bundle_verified": True, "system_modified": False,
                          "rt_kernel": RT, "driver": DRIVER, "oem_fallback": OEM,
                          "experimental_rt_driver": True}, indent=2))


if __name__ == "__main__":
    main()
