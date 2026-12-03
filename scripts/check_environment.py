import importlib
import platform
import sys


def check_environment() -> dict:
    info: dict = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {},
        "cuda": {},
    }

    for pkg in ["torch", "cv2", "scipy", "numpy", "PIL", "h5py", "yaml", "pytest", "pysocialforce"]:
        try:
            mod = importlib.import_module(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            info["packages"][pkg] = f"MISSING ({exc})"

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        info["cuda"] = {
            "available": cuda_ok,
            "runtime_version": torch.version.cuda,
            "device_count": torch.cuda.device_count() if cuda_ok else 0,
            "device_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else 0.0,
        }
    except Exception as exc:
        info["cuda"] = {"available": False, "error": str(exc)}

    return info


if __name__ == "__main__":
    report = check_environment()
    print(f"Python: {report['python_version']} | Platform: {report['platform']}")
    print("CUDA:", report["cuda"])
    for k, v in report["packages"].items():
        print(f"  {k}: {v}")
