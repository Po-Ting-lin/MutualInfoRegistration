import subprocess
import re
import statistics
import csv

def run_benchmark():
    image_sizes = [128, 256, 512, 1024]
    search_dims = [15]
    executable = "./build/MutualInfoRegistration"
    csv_file = "benchmark_results.csv"

    results = []

    print(f"{'Img Size':<10} | {'Search Dim':<10} | {'CPU (ms)':<10} | {'GPU Sort (ms)':<15} | {'GPU Hist (ms)':<15} | {'GPU Hist2 (ms)':<15} | {'GPU NGF-FFT (ms)':<16} | {'GPU CMIF-FFT (ms)':<17} | {'GPU CR (ms)':<15} | {'Shift X':<10} | {'Shift Y':<10}")
    print("-" * 182)
    
    # Initialize list to store data for CSV
    csv_data = []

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
                # "  CPU Max MI:        -7.02387 [3, 1]"
                
                cpu_match = re.search(r"CPU Time:\s+([\d\.]+)\s+ms", output)
                gpu_sort_match = re.search(r"GPU \(Sort\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_hist_match = re.search(r"GPU \(Hist\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_hist2_match = re.search(r"GPU \(Hist2\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_ngf_match = re.search(r"GPU \(NGF-FFT\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_cmif_match = re.search(r"GPU \(CMIF-FFT\) Time:\s+([\d\.]+)\s+ms", output)
                gpu_cr_match = re.search(r"GPU \(CR\) Time:\s+([\d\.]+)\s+ms", output)
                
                # Parse shift from CPU Max MI line (assuming ground truth or stable reference)
                shift_match = re.search(r"CPU Max MI:.*\[(-?\d+), (-?\d+)\]", output)

                cpu_time = float(cpu_match.group(1)) if cpu_match else 0.0
                gpu_sort_time = float(gpu_sort_match.group(1)) if gpu_sort_match else 0.0
                gpu_hist_time = float(gpu_hist_match.group(1)) if gpu_hist_match else 0.0
                gpu_hist2_time = float(gpu_hist2_match.group(1)) if gpu_hist2_match else 0.0
                gpu_ngf_time = float(gpu_ngf_match.group(1)) if gpu_ngf_match else 0.0
                gpu_cmif_time = float(gpu_cmif_match.group(1)) if gpu_cmif_match else 0.0
                gpu_cr_time = float(gpu_cr_match.group(1)) if gpu_cr_match else 0.0
                
                shift_x = int(shift_match.group(1)) if shift_match else 0
                shift_y = int(shift_match.group(2)) if shift_match else 0

                speedup_sort = cpu_time / gpu_sort_time if gpu_sort_time > 0 else 0.0
                speedup_hist = cpu_time / gpu_hist_time if gpu_hist_time > 0 else 0.0

                print(f"{size:<10} | {dim:<10} | {cpu_time:<10.4f} | {gpu_sort_time:<15.4f} | {gpu_hist_time:<15.4f} | {gpu_hist2_time:<15.4f} | {gpu_ngf_time:<16.4f} | {gpu_cmif_time:<17.4f} | {gpu_cr_time:<15.4f} | {shift_x:<10} | {shift_y:<10}")
                
                csv_data.append([size, dim, cpu_time, gpu_sort_time, gpu_hist_time, gpu_hist2_time, gpu_ngf_time, gpu_cmif_time, gpu_cr_time, shift_x, shift_y])

            except subprocess.CalledProcessError as e:
                print(f"Error running for {size}x{dim}: {e}")
            except Exception as e:
                print(f"Error parsing for {size}x{dim}: {e}")

    # Write to CSV
    try:
        with open(csv_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["image_size", "search_dim", "time_method1", "time_method2", "time_method3", "time_method4", "time_method5", "time_method6", "time_method7", "shift_x", "shift_y"])
            writer.writerows(csv_data)
        print(f"\nResults saved to {csv_file}")
    except IOError as e:
        print(f"Error writing to CSV file: {e}")

if __name__ == "__main__":
    run_benchmark()
