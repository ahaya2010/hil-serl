"""为 xcore Conda 环境绑定当前系统及架构对应的本地 SDK。"""

import platform
import sys
import sysconfig
from pathlib import Path


def main():
    prefix = Path(sys.prefix).resolve()
    if prefix.name != "xcore" or not (prefix / "conda-meta").is_dir():
        raise SystemExit("请使用 xcore Conda 环境中的 Python 执行此脚本。")
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("请使用 Python 3.11 的 xcore Conda 环境。")

    project_dir = Path(__file__).resolve().parent.parent
    release_dir = project_dir / "xcoresdk_python" / "Release"
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows" and machine in ("amd64", "x86_64"):
        sdk_dir = release_dir / "windows"
    elif system == "Linux" and machine in ("amd64", "x86_64"):
        sdk_dir = release_dir / "linux"
    elif system == "Linux" and machine in ("aarch64", "arm64"):
        sdk_dir = release_dir / "linux" / "arm"
    else:
        raise SystemExit(
            f"不支持的系统或架构：{system} {machine}；"
            "SDK 仅提供 Windows x64、Linux x86_64 和 Linux ARM64 版本。"
        )

    extension = sdk_dir / f"xCoreSDK_python{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not extension.is_file():
        raise SystemExit(f"未找到与当前 Python ABI 匹配的 SDK：{extension}")
    if system == "Windows" and not (sdk_dir / "xCoreSDK.dll").is_file():
        raise SystemExit(f"未找到 SDK 依赖库：{sdk_dir / 'xCoreSDK.dll'}")

    site_packages = Path(sysconfig.get_path("purelib")).resolve()
    if not site_packages.is_relative_to(prefix):
        raise SystemExit(f"拒绝向当前 Conda 环境之外写入文件：{site_packages}")

    pth_file = site_packages / "xcore_sdk.pth"
    marker = "# Managed by rokae_xCore/scripts/setup_sdk.py."
    content = f"{marker}\n{sdk_dir}\n"
    if system == "Windows":
        # .pth 使用 ASCII 转义，兼容 Windows 非 UTF-8 编码环境中的中文路径。
        sdk_path = ascii(str(sdk_dir))
        # 保留句柄，使 SDK 的 DLL 搜索目录在整个 Python 进程中保持有效。
        content = (
            f"{marker}\nimport os, sys; sys.path.append({sdk_path}); "
            f"sys._xcore_sdk_dll_directory = os.add_dll_directory({sdk_path})\n"
        )
    if pth_file.is_symlink():
        raise SystemExit(f"拒绝覆盖符号链接，请先检查：{pth_file}")
    if pth_file.exists():
        previous = pth_file.read_text(encoding="utf-8")
        if previous == content:
            print(f"SDK 路径已配置，无需修改：{pth_file}")
            return
        if not previous.startswith(f"{marker}\n"):
            raise SystemExit(f"文件已存在且不是本脚本管理的配置，请先检查：{pth_file}")

    pth_file.write_text(content, encoding="utf-8")
    print(f"已配置：{pth_file}")
    print(f"SDK 路径：{sdk_dir}")
    print("配置将在新启动的 Python 进程中生效。")


if __name__ == "__main__":
    main()

