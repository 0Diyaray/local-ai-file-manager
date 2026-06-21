import os
import sys
import config


# -- Global DLL Search Path Hack (Windows Only) --------------------------------
# Ensures OCR, Embedding, and ONNX Runtime can find NVIDIA helper DLLs.
if os.name == 'nt':
    _dll_dirs: list[str] = []

    if getattr(sys, 'frozen', False):
        meipass = getattr(sys, '_MEIPASS', None)
        if meipass:
            _dll_dirs.append(meipass)
    else:
        possible_paths = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Lib", "site-packages"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv", "Lib", "site-packages"),
        ]
        for venv_site_packages in possible_paths:
            if not os.path.exists(venv_site_packages):
                continue
            for pkg in ["cudnn", "cublas", "cuda_nvrtc", "cuda_runtime", "cufft", "curand", "cusolver", "cusparse", "nvjitlink"]:
                bin_path = os.path.join(venv_site_packages, "nvidia", pkg, "bin")
                if os.path.exists(bin_path):
                    _dll_dirs.append(bin_path)
            ort_capi = os.path.join(venv_site_packages, "onnxruntime", "capi")
            if os.path.exists(ort_capi):
                _dll_dirs.append(ort_capi)
            if _dll_dirs:
                break

    for bin_path in _dll_dirs:
        try:
            os.add_dll_directory(bin_path)
            os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass 
