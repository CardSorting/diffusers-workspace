# Common package initialization
import sys

def patch_libraries():
    """Unifies all library monkey-patches (e.g., basicsr/torchvision fix)."""
    try:
        import torchvision.transforms.functional as F
        import torchvision.transforms
        
        # basicsr incompatibility with torchvision 0.17+
        sys.modules["torchvision.transforms.functional_tensor"] = F
        if not hasattr(torchvision.transforms, "functional_tensor"):
            torchvision.transforms.functional_tensor = F
        print("[Init] Library patches applied globally.")
    except ImportError:
        pass

patch_libraries()
