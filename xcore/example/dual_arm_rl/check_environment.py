"""仅检查依赖导入，不构造机器人对象、不打开鼠标、不访问网络。"""
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 11):
    raise SystemExit("本包附带 Linux x86_64 / CPython 3.11 SDK；请换用对应解释器或厂商 SDK。")

sys.path.insert(0, str(ROOT / "sdk"))
import numpy as np
from Release.linux import xCoreSDK_python as sdk

assert Path(sdk.__file__).resolve().is_relative_to(ROOT / "sdk"), "加载到了包外的 SDK"
print("Python:", sys.version.split()[0], platform.system(), platform.machine())
print("NumPy:", np.__version__)
print("SDK:", sdk.__file__)
if np.__version__ != "1.26.4":
    print("提示：当前 NumPy 与已验证版本 1.26.4 不同。")
sys.path.insert(0, str(ROOT / "vendor"))
try:
    import pyspacemouse
    assert hasattr(pyspacemouse, "AxisConvention")
    assert Path(pyspacemouse.__file__).resolve().is_relative_to(ROOT / "vendor")
    print("SpaceMouse（可选）:", pyspacemouse.__file__)
except ImportError as exc:
    print("SpaceMouse 可选依赖未就绪；不影响 ServoL。需要时安装 requirements-spacemouse.txt。", exc)
print("依赖导入检查完成；未连接机器人，未打开鼠标。")
