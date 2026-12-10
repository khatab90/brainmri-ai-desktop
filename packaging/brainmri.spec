# PyInstaller spec: one-folder Windows build (more reliable and faster to start than a one-file EXE).
#   uv run pyinstaller packaging/brainmri.spec --noconfirm
import re
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"
VERSION = re.search(r'__version__ = "([^"]+)"', (SRC / "brainmri" / "__init__.py").read_text()).group(1)
RES = SRC / "brainmri" / "resources"
for required in (RES / "models" / "convnextv2_tiny.safetensors", RES / "models" / "resnet50.safetensors"):
    if not required.is_file():
        raise SystemExit(f"{required} missing: run tools/assemble_models.py first")

version_file = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    nums = tuple(int(x) for x in VERSION.split(".")[:3]) + (0,)
    version_file = VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums),
        kids=[StringFileInfo([StringTable("040904B0", [
            StringStruct("ProductName", "BrainMRI AI"),
            StringStruct("FileDescription", "BrainMRI AI - research brain MRI classification"),
            StringStruct("FileVersion", VERSION), StringStruct("ProductVersion", VERSION),
            StringStruct("OriginalFilename", "BrainMRI-AI.exe"),
            StringStruct("LegalCopyright", "MIT License (application code); model weights CC BY-NC 4.0"),
        ])]), VarFileInfo([VarStruct("Translation", [1033, 1200])])])

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(SRC)],
    datas=[(str(RES), "brainmri/resources")],
    # torchvision 0.29 loads its C++ ops from `_C_stable` dynamically; the PyInstaller contrib hook still names
    # the old `_C`, so without this the extension is not bundled and importing torchvision fails
    # ("operator torchvision::nms does not exist").
    hiddenimports=["brainmri.__main__", "matplotlib.backends.backend_qtagg", "torchvision._C_stable"],
    excludes=["tkinter", "pandas", "scipy", "sklearn", "pytest", "IPython", "jupyter", "notebook",
              "torch.utils.tensorboard", "tensorboard", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore"],
    noarchive=False,
)
# torch ships pickled test assets (e.g. torch/bin/test_interpreter_async.pt); the app never loads pickles.
a.datas = [d for d in a.datas if not d[0].lower().endswith((".pt", ".pth"))]
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="BrainMRI-AI",
    console=False,
    icon=str(RES / "icons" / "app.ico"),
    version=version_file,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="BrainMRI-AI", upx=False)
