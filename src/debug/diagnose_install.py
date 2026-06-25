import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.utils.debug_log import debug_log


def main() -> None:
    req = Path("requirements.txt")
    run_id = "pre-fix"
    lines = []
    if req.exists():
        lines = [x.strip() for x in req.read_text(encoding="utf-8").splitlines() if x.strip() and not x.strip().startswith("#")]

    # #region agent log
    debug_log(
        run_id=run_id,
        hypothesis_id="H1",
        location="src/debug/diagnose_install.py:13",
        message="Requirement inventory",
        data={"packages": lines, "package_count": len(lines)},
    )
    # #endregion

    has_sentence_transformers = any(x.lower().startswith("sentence-transformers") for x in lines)
    # #region agent log
    debug_log(
        run_id=run_id,
        hypothesis_id="H1",
        location="src/debug/diagnose_install.py:25",
        message="Check if torch-transitive package exists",
        data={"has_sentence_transformers": has_sentence_transformers},
    )
    # #endregion

    gpu_heavy_markers = ["sentence-transformers", "torch", "tensorflow", "jax"]
    heavy_detected = [x for x in lines if any(m in x.lower() for m in gpu_heavy_markers)]
    # #region agent log
    debug_log(
        run_id=run_id,
        hypothesis_id="H2",
        location="src/debug/diagnose_install.py:37",
        message="Potential large-download dependencies",
        data={"heavy_detected": heavy_detected},
    )
    # #endregion

    print("Install diagnostic complete.")
    print(f"requirements entries: {len(lines)}")
    print(f"contains sentence-transformers: {has_sentence_transformers}")
    print(f"potential heavy deps: {heavy_detected}")


if __name__ == "__main__":
    main()
