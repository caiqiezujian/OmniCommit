from importlib import metadata
import platform


def runtime_versions():
    """Identify the active export/consumer environment without loading CUDA."""
    versions = {"python": platform.python_version()}
    for package in ("ms-swift", "vllm", "transformers", "tokenizers", "torch", "huggingface-hub", "safetensors"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions
