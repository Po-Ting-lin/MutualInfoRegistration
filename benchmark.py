import subprocess
import re
import statistics

def run_benchmark():
    image_sizes = [128, 256, 512, 1024, 2048]
    search_dims = [5, 9, 13, 17, 21, 25]
    executable = "./build/MutualInfoRegistration"

    results = []

    print(f"{'Img Size':<10} | {'Search Dim':<10} | {'CPU (ms)':<10} | {'GPU Sort (ms)':<15} | {'GPU Hist (ms)':<15} | {'Speedup Sort':<15} | {'Speedup Hist':<15}")
    print("-" * 105)

    for size in image_sizes:
        for dim in search_dims:
            try:
                # Run the command
                cmd = [executable, str(size), str(dim)]
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                output = result.stdout

                # Parse output using regex
                # Expected format based on main.cpp:
                # "  CPU Time:         123.45 ms ..."
                # "  GPU (Sort) Time:  12.34 ms ..."
                # "  GPU (Hist) Time:  5.67 ms"
                
                cpu_match = re.search(r"CPU Time:\s+([\d\.]+)\s+ms", output)
                gpu_sort_match = re.search(r"GPU \(Sort\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_hist_match = re.search(r"GPU \(Hist\) Time:\s+([\d\.]+)\s+ms", output)

                cpu_time = float(cpu_match.group(1)) if cpu_match else 0.0
                gpu_sort_time = float(gpu_sort_match.group(1)) if gpu_sort_match else 0.0
                gpu_hist_time = float(gpu_hist_match.group(1)) if gpu_hist_match else 0.0

                speedup_sort = cpu_time / gpu_sort_time if gpu_sort_time > 0 else 0.0
                speedup_hist = cpu_time / gpu_hist_time if gpu_hist_time > 0 else 0.0

                print(f"{size:<10} | {dim:<10} | {cpu_time:<10.4f} | {gpu_sort_time:<15.4f} | {gpu_hist_time:<15.4f} | {speedup_sort:<15.2f} | {speedup_hist:<15.2f}")
                
            except subprocess.CalledProcessError as e:
                print(f"Error running for {size}x{dim}: {e}")
            except Exception as e:
                print(f"Error parsing for {size}x{dim}: {e}")

if __name__ == "__main__":
    run_benchmark()
