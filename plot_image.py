import argparse
import csv
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

def load_image(path):
    # Load as grayscale
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    return img

def main():
    parser = argparse.ArgumentParser(description="Plot registration results.")
    parser.add_argument("--size", type=int, required=True, help="Image size used in benchmark")
    parser.add_argument("--dim", type=int, required=True, help="Search dimension used in benchmark")
    parser.add_argument("--output", type=str, default="result_plot.png", help="Output filename for plot")
    args = parser.parse_args()

    # 1. Read CSV to find results
    csv_file = "benchmark_results.csv"
    shift_x = 0
    shift_y = 0
    found = False

    try:
        with open(csv_file, mode='r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                if int(row["image_size"]) == args.size and int(row["search_dim"]) == args.dim:
                    shift_x = int(row["shift_x"])
                    shift_y = int(row["shift_y"])
                    found = True
                    break
    except FileNotFoundError:
        print(f"Error: {csv_file} not found. Please run benchmark.py first.")
        return

    if not found:
        print(f"No results found for size={args.size}, dim={args.dim} in {csv_file}")
        return

    print(f"Found result: ShiftX={shift_x}, ShiftY={shift_y}")

    # 2. Load Images
    # Assuming images are in the current directory or known paths
    img1_path = "img1.png"
    img2_path = "img2.png"
    
    if not os.path.exists(img1_path):
        # Try project path
        img1_path = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img1.png"
        img2_path = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img2.png"

    try:
        img1_full = load_image(img1_path)
        img2_full = load_image(img2_path)
    except Exception as e:
        print(e)
        return

    # 3. Resize Images
    img1 = cv2.resize(img1_full, (args.size, args.size))
    img2 = cv2.resize(img2_full, (args.size, args.size))

    # 4. Crop Logic (Replicating main.cpp)
    margin = args.dim // 2
    crop_size = args.size - 2 * margin
    
    # Template (ImgA) - Fixed at Center/Margin
    # main.cpp: cv::Rect roiA(margin, margin, cropSize, cropSize);
    # NumPy slicing: [y:y+h, x:x+w]
    crop1 = img1[margin:margin+crop_size, margin:margin+crop_size]

    # Matched (ImgB) - Shifted
    # main.cpp: bestX = margin + shiftX, bestY = margin + shiftY
    # ImgB ROI: cv::Rect roiB(bestX, bestY, cropSize, cropSize)
    best_x = margin + shift_x
    best_y = margin + shift_y
    
    # Ensure bounds
    best_x = max(0, min(best_x, args.size - crop_size))
    best_y = max(0, min(best_y, args.size - crop_size))

    crop2 = img2[best_y:best_y+crop_size, best_x:best_x+crop_size]

    # 5. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Template
    axes[0].imshow(crop1, cmap='gray')
    axes[0].set_title("Template (Img1)\nFixed Crop")
    axes[0].axis('off')

    # Plot 2: Matched
    axes[1].imshow(crop2, cmap='gray')
    axes[1].set_title(f"Matched (Img2)\nShift: ({shift_x}, {shift_y})")
    axes[1].axis('off')

    # Plot 3: Overlay
    # Create RGB image: R=Img1, G=Img2, B=0
    overlay = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    overlay[..., 0] = crop1  # Red channel
    overlay[..., 1] = crop2  # Green channel
    
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay\nRed: Img1, Green: Img2")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()
    # plt.savefig(args.output)
    # print(f"Plot saved to {args.output}")

if __name__ == "__main__":
    main()
