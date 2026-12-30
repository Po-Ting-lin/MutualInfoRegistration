import subprocess
import re
import sys

EXECUTABLE = "./build/MutualInfoRegistration"
IMAGE_SIZES = [128, 256, 512, 1024]
SEARCH_DIM = 15
MI_TOLERANCE = 1e-3
NGF_TOLERANCE = 1e-4
CMIF_TOLERANCE = 1e-4
CR_TOLERANCE = 1e-4


def parse_result(output):
    """Parse MI values and shifts from program output."""
    methods = {}

    # CPU Max MI:        -7.02387 [3, 1]
    # GPU (Sort) Max MI: -7.02387 [3, 1]
    # GPU (Hist) Max MI: -7.02387 [3, 1]
    # GPU (Hist2) Max MI: -7.02387 [3, 1]
    patterns = {
        "CPU":   r"CPU Max MI:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "Sort":  r"GPU \(Sort\) Max MI:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "Hist":  r"GPU \(Hist\) Max MI:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "Hist2": r"GPU \(Hist2\) Max MI:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        # Method 4 has its own score, so it is compared with the CPU NGF search
        "CPU_NGF": r"CPU Max NGF:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "NGF":     r"GPU \(NGF-FFT\) Max NGF:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        # Method 5 returns the full MI of 16-bin images, so it is compared with the CPU CMIF search
        "CPU_CMIF": r"CPU Max CMIF:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "CMIF":     r"GPU \(CMIF-FFT\) Max CMIF:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        # Method 6 returns a correlation ratio in [0, 1], so it is compared with the CPU CR search
        "CPU_CR": r"CPU Max CR:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
        "CR":     r"GPU \(CR\) Max CR:\s+([-\d\.e+]+)\s+\[(-?\d+),\s*(-?\d+)\]",
    }

    for name, pat in patterns.items():
        m = re.search(pat, output)
        if m:
            methods[name] = {
                "mi": float(m.group(1)),
                "shift_x": int(m.group(2)),
                "shift_y": int(m.group(3)),
            }

    # Check if Method 2 was skipped
    if "Hist" not in methods and re.search(r"\[SKIP\] Method 2", output):
        methods["Hist"] = None

    return methods


def check_match(cpu, gpu, name, metric="MI", tolerance=MI_TOLERANCE):
    """Compare a GPU method result against CPU. Returns (passed, message)."""
    if gpu is None:
        return True, f"  [SKIP] {name} (searchDim exceeds limit)"

    mi_diff = abs(cpu["mi"] - gpu["mi"])
    shift_match = cpu["shift_x"] == gpu["shift_x"] and cpu["shift_y"] == gpu["shift_y"]
    passed = mi_diff < tolerance and shift_match

    status = "PASS" if passed else "FAIL"
    msg = (
        f"  [{status}] {name}: "
        f"{metric}={gpu['mi']:.6f} [{gpu['shift_x']}, {gpu['shift_y']}]"
        f"  (CPU: {metric}={cpu['mi']:.6f} [{cpu['shift_x']}, {cpu['shift_y']}], "
        f"{metric} diff={mi_diff:.2e})"
    )
    return passed, msg


def main():
    all_passed = True

    for size in IMAGE_SIZES:
        print(f"=== Image Size: {size}x{size}, Search Dim: {SEARCH_DIM} ===")

        try:
            result = subprocess.run(
                [EXECUTABLE, str(size), str(SEARCH_DIM)],
                capture_output=True, text=True, check=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"  [ERROR] Process failed: {e.stderr.strip()}")
            all_passed = False
            continue
        except FileNotFoundError:
            print(f"  [ERROR] Executable not found: {EXECUTABLE}")
            print("  Run: mkdir build && cd build && cmake .. && make -j$(nproc)")
            sys.exit(1)

        methods = parse_result(result.stdout)

        if "CPU" not in methods:
            print("  [ERROR] Could not parse CPU result")
            all_passed = False
            continue

        cpu = methods["CPU"]
        print(f"  CPU:   MI={cpu['mi']:.6f} [{cpu['shift_x']}, {cpu['shift_y']}]")

        for method_key, method_name in [("Sort", "Method 1 (Sort)"), ("Hist", "Method 2 (Hist)"), ("Hist2", "Method 3 (Hist2)")]:
            gpu = methods.get(method_key)
            passed, msg = check_match(cpu, gpu, method_name)
            print(msg)
            if not passed:
                all_passed = False

        # Method 4 (NGF-FFT), Method 5 (CMIF-FFT) and Method 6 (CR)
        for metric, method_name, tolerance in [("NGF", "Method 4 (NGF-FFT)", NGF_TOLERANCE), ("CMIF", "Method 5 (CMIF-FFT)", CMIF_TOLERANCE), ("CR", "Method 6 (CR)", CR_TOLERANCE)]:
            if f"CPU_{metric}" not in methods or metric not in methods:
                print(f"  [ERROR] Could not parse {metric} result")
                all_passed = False
                continue
            passed, msg = check_match(methods[f"CPU_{metric}"], methods[metric], method_name, metric, tolerance)
            print(msg)
            if not passed:
                all_passed = False

        print()

    print("=" * 50)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
