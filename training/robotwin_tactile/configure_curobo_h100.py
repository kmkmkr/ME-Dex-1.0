"""Enable the PyTorch alternatives to CuRobo's fused optimizer kernels."""

from importlib.util import find_spec
from pathlib import Path
import re
import sys


def main():
    spec = find_spec("curobo")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install CuRobo in the RoboTwin Pixi environment first")
    package = Path(spec.origin).resolve().parent
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"CuRobo is outside the active environment: {package}")

    # CuRobo 0.7.8's fused LBFGS, line search, and update-best kernels can
    # raise an illegal instruction during MotionGen warmup on H100.
    setting = re.compile(
        r"^(\s*use_cuda_(?:kernel|line_search_kernel|update_best_kernel):\s*)"
        r"(?:true|false)\b",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    config_dir = package / "content" / "configs" / "task"
    matches = 0
    for path in sorted(config_dir.glob("*.yml")):
        original = path.read_text(encoding="utf-8")
        updated, count = setting.subn(r"\g<1>False", original)
        matches += count
        if updated != original:
            path.write_text(updated, encoding="utf-8")
    if not matches:
        raise RuntimeError(f"No CuRobo optimizer settings found in {config_dir}")
    print(f"Configured {matches} CuRobo optimizer settings for H100")


if __name__ == "__main__":
    main()
