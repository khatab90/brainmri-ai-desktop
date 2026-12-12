"""Windows taskbar integration: the process's AppUserModelID and the icon Windows shows for the main window.

Windows can take a taskbar button's icon from three places: the shortcut whose AppUserModelID matches the
running process, the icon sent to the window (``WM_SETICON``, which Qt does from ``setWindowIcon``) and the icon
of the window's class. Qt registers its window class with the generic Windows application icon unless the
executable has an icon resource named ``IDI_ICON1``; PyInstaller stores it as resource 1, so the packaged app
puts the executable's own icon on the class and on the window. The installer gives its shortcuts the same
AppUserModelID (``packaging/installer.iss``), so pinned and running buttons are one taskbar item.
Everything here is a no-op outside Windows.
"""
from __future__ import annotations

import logging
import sys

from brainmri import APP_ID

log = logging.getLogger(__name__)

# Fixed across versions so a pinned taskbar button keeps working after an update; must equal the
# AppUserModelID of the installer's shortcuts.
APP_USER_MODEL_ID = APP_ID

_WM_SETICON, _WM_GETICON = 0x0080, 0x007F
_ICON_SMALL, _ICON_BIG = 0, 1
_GCLP_HICON, _GCLP_HICONSM = -14, -34
_IMAGE_ICON, _SM_CXICON, _SM_CXSMICON = 1, 11, 49
_IDI_APPLICATION = 32512
_EXE_ICON_ID = 1   # PyInstaller's icon group resource


def _user32():
    import ctypes
    from ctypes import wintypes

    u = ctypes.WinDLL("user32", use_last_error=True)
    u.LoadImageW.restype = wintypes.HANDLE
    u.LoadImageW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p, wintypes.UINT, ctypes.c_int, ctypes.c_int,
                             wintypes.UINT]
    u.LoadIconW.restype = wintypes.HICON
    u.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    u.SetClassLongPtrW.restype = ctypes.c_void_p
    u.SetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
    u.GetClassLongPtrW.restype = ctypes.c_void_p
    u.GetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    u.SendMessageW.restype = ctypes.c_void_p
    u.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p]
    u.GetSystemMetrics.restype = ctypes.c_int
    u.GetSystemMetrics.argtypes = [ctypes.c_int]
    return u


def set_app_user_model_id() -> None:
    """Identify the process to the taskbar with the same ID as the installed shortcuts."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        log.warning("Could not set the Windows AppUserModelID; the taskbar may group the app with others")


def use_executable_icon(hwnd: int) -> None:
    """Give the window and its window class the icon embedded in the packaged executable."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    try:
        import ctypes
        from ctypes import wintypes

        u = _user32()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        module = kernel32.GetModuleHandleW(None)
        big = u.LoadImageW(module, _EXE_ICON_ID, _IMAGE_ICON, u.GetSystemMetrics(_SM_CXICON),
                           u.GetSystemMetrics(_SM_CXICON), 0)
        small = u.LoadImageW(module, _EXE_ICON_ID, _IMAGE_ICON, u.GetSystemMetrics(_SM_CXSMICON),
                             u.GetSystemMetrics(_SM_CXSMICON), 0)
        if not big or not small:
            log.warning("The executable has no icon resource %d; the taskbar shows the window icon", _EXE_ICON_ID)
            return
        u.SetClassLongPtrW(hwnd, _GCLP_HICON, big)
        u.SetClassLongPtrW(hwnd, _GCLP_HICONSM, small)
        u.SendMessageW(hwnd, _WM_SETICON, _ICON_BIG, big)
        u.SendMessageW(hwnd, _WM_SETICON, _ICON_SMALL, small)
    except (AttributeError, OSError):
        log.warning("Could not apply the executable's icon to the main window", exc_info=True)


def taskbar_identity(hwnd: int) -> dict:
    """What the taskbar sees for ``hwnd``: the process AppUserModelID and whether the window and its class
    carry a real icon (not the generic Windows application icon). Used by the UI smoke run on Windows."""
    import ctypes
    from ctypes import wintypes

    u = _user32()
    generic = u.LoadIconW(None, _IDI_APPLICATION)
    window_icon = u.SendMessageW(hwnd, _WM_GETICON, _ICON_BIG, 0)
    class_icon = u.GetClassLongPtrW(hwnd, _GCLP_HICON)
    aumid = None
    ptr = wintypes.LPWSTR()
    if ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(ptr)) == 0:
        aumid = ptr.value
        ctypes.windll.ole32.CoTaskMemFree(ptr)
    return {"app_user_model_id": aumid, "window_icon": bool(window_icon),
            "class_icon": bool(class_icon) and class_icon != generic}
