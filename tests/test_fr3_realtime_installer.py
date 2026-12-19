"""Boot-entry and package-plan guards without administrator or hardware access."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rt_installer", ROOT / "scripts/install_fr3_realtime.py")
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)

MENU = """
menuentry 'Ubuntu' --class ubuntu $menuentry_id_option 'gnulinux-simple-test-uuid' {
submenu 'Ubuntu 的高级选项' $menuentry_id_option 'gnulinux-advanced-test-uuid' {
    menuentry 'Ubuntu, with Linux 6.17.0-1032-oem' --class ubuntu $menuentry_id_option 'gnulinux-6.17.0-1032-oem-advanced-test-uuid' {
    menuentry 'Ubuntu, with Linux 6.17.0-1032-oem (recovery mode)' $menuentry_id_option 'gnulinux-6.17.0-1032-oem-recovery-test-uuid' {
    menuentry 'Ubuntu, with Linux 6.8.1-1015-realtime' $menuentry_id_option 'gnulinux-6.8.1-1015-realtime-advanced-test-uuid' {
}
"""


class InstallerGuards(unittest.TestCase):
    def test_persistent_oem_id_ignores_translation_and_menu_order(self):
        expected = "gnulinux-advanced-test-uuid>gnulinux-6.17.0-1032-oem-advanced-test-uuid"
        self.assertEqual(INSTALLER.grub_entry_id(MENU, INSTALLER.OEM_KERNEL), expected)
        reversed_entries = "\n".join(reversed(MENU.splitlines()))
        self.assertEqual(INSTALLER.grub_entry_id(reversed_entries, INSTALLER.OEM_KERNEL), expected)

    def test_rt_entry_is_distinct_from_recovery(self):
        result = INSTALLER.grub_entry_id(MENU, INSTALLER.RT_KERNEL)
        self.assertIn("6.8.1-1015-realtime-advanced", result)
        self.assertNotIn("recovery", result)

    def test_missing_or_ambiguous_entry_is_rejected(self):
        for menu in ("", MENU + MENU):
            with self.subTest(menu=menu):
                with self.assertRaises(ValueError):
                    INSTALLER.grub_entry_id(menu, INSTALLER.OEM_KERNEL)

    def test_reviewed_package_plan(self):
        plan = "0 upgraded, 2 newly installed, 0 to remove and 0 not upgraded.\n"
        plan += "Inst linux-image-realtime (6.8.1-1015.16 Ubuntu [amd64])\n"
        plan += "Inst rt-tests (2.5-1 Ubuntu [amd64])\n"
        self.assertEqual(INSTALLER.validate_apt_plan(plan, {}),
                         {"linux-image-realtime": "6.8.1-1015.16", "rt-tests": "2.5-1"})

    def test_removal_upgrade_or_driver_change_is_rejected(self):
        plans = [
            "0 upgraded, 0 newly installed, 1 to remove\nRemv nvidia-driver-595-open [1]\n",
            "1 upgraded, 0 newly installed, 0 to remove\nInst nvidia-driver-595-open [1] (2 Ubuntu)\n",
            "0 upgraded, 1 newly installed, 0 to remove\nInst nvidia-dkms-595-open (1 Ubuntu)\n",
            "0 upgraded, 1 newly installed, 0 to remove\nInst rt-tests (2.6-1 Ubuntu)\n",
        ]
        for plan in plans:
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    INSTALLER.validate_apt_plan(plan, {})

    def test_reinstall_or_incomplete_plan_is_rejected(self):
        plan = "0 upgraded, 1 newly installed, 0 to remove\nInst rt-tests (2.5-1 Ubuntu)\n"
        with self.assertRaises(ValueError):
            INSTALLER.validate_apt_plan(plan, {"rt-tests": "2.5-1"})
        with self.assertRaises(ValueError):
            INSTALLER.validate_apt_plan(plan.replace("1 newly", "2 newly"), {})


if __name__ == "__main__":
    unittest.main()
