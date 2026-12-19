"""RT display boot-entry and bundle-path checks; no root or hardware needed."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import install_fr3_realtime_gpu as installer


MENU = """
submenu 'Ubuntu 的高级选项' --id 'gnulinux-advanced-example' {
    menuentry 'Ubuntu, with Linux 6.8.1-1015-realtime' --id 'gnulinux-6.8.1-1015-realtime-advanced-example' {
        linux /boot/vmlinuz-6.8.1-1015-realtime root=UUID=example ro quiet
        initrd /boot/initrd.img-6.8.1-1015-realtime
    }
    menuentry 'Ubuntu recovery' --id 'gnulinux-6.8.1-1015-realtime-recovery-example' {
        linux /boot/vmlinuz-6.8.1-1015-realtime root=UUID=example ro recovery
        initrd /boot/initrd.img-6.8.1-1015-realtime
    }
}
"""


class TrialGuards(unittest.TestCase):
    def test_trial_copies_only_normal_entry_and_preserves_root(self):
        result = installer.trial_entry(MENU)
        self.assertIn(installer.TRIAL_ID, result)
        self.assertIn("root=UUID=example ro quiet", result)
        self.assertIn("nvidia_drm.modeset=1 nvidia_drm.fbdev=1", result)
        self.assertNotIn("recovery", result)
        self.assertNotIn("submenu", result)

    def test_ambiguous_or_missing_kernel_is_rejected(self):
        for text in ("", MENU + MENU, MENU.replace("vmlinuz-", "other-")):
            with self.assertRaises(ValueError):
                installer.trial_entry(text)

    def test_bundle_path_cannot_escape_or_follow_outside_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            bundle = parent / "bundle"
            bundle.mkdir()
            (bundle / "valid.ko").write_text("test")
            (parent / "outside.ko").write_text("test")
            (bundle / "link.ko").symlink_to(parent / "outside.ko")
            self.assertEqual(installer.bundle_file(bundle, "valid.ko"), bundle / "valid.ko")
            for relative in ("../outside.ko", "link.ko", "missing.ko"):
                with self.assertRaises(ValueError):
                    installer.bundle_file(bundle, relative)


if __name__ == "__main__":
    unittest.main()
