#include <vector>
#include <opencv2/opencv.hpp>
#include "MutualInfoSortBasedRegistration.h"
#include "MutualInfoHistBasedRegistration.h"

float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);
float computeFullMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./MutualInfoRegistration <image_size> <search_dim>" << std::endl;
        return -1;
    }

    int imageSize = std::atoi(argv[1]);
    int searchDim = std::atoi(argv[2]);
    
    if (searchDim % 2 == 0) {
        std::cerr << "Error: Search dimension must be odd." << std::endl;
        return -1;
    }

    int margin = searchDim / 2;
    int cropSize = imageSize - 2 * margin;

    std::cout << "Registration Config:" << std::endl;
    std::cout << "  Image Size: " << imageSize << "x" << imageSize << std::endl;
    std::cout << "  Search Dim: " << searchDim << "x" << searchDim << std::endl;
    std::cout << "  Crop Size:  " << cropSize << "x" << cropSize << std::endl;
    std::cout << "  Margin:     " << margin << std::endl;

    // 1. Load & Resize Images
    std::string imgPath1 = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img1-2048.png";
    std::string imgPath2 = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img2-2048.png";
    
    cv::Mat matA_full = cv::imread(imgPath1, cv::IMREAD_GRAYSCALE);
    cv::Mat matB_full = cv::imread(imgPath2, cv::IMREAD_GRAYSCALE);

    if (matA_full.empty() || matB_full.empty()) {
        std::cerr << "Error: Could not load images." << std::endl;
        // Fallback for relative path
         matA_full = cv::imread("img1-2048.png", cv::IMREAD_GRAYSCALE);
         matB_full = cv::imread("img2-2048.png", cv::IMREAD_GRAYSCALE);
         if (matA_full.empty()) return -1;
    }

    cv::resize(matA_full, matA_full, cv::Size(imageSize, imageSize));
    cv::resize(matB_full, matB_full, cv::Size(imageSize, imageSize));

    // 2. Prepare Pinned Memory for Crops
    int cropPixels = cropSize * cropSize;
    uchar* ptrA_crop = nullptr;
    uchar* ptrB_crop = nullptr;
    
    Check(cudaMallocHost((void**)&ptrA_crop, cropPixels * sizeof(uchar)));
    Check(cudaMallocHost((void**)&ptrB_crop, cropPixels * sizeof(uchar)));

    // Define ROI for Template (ImgA) - Fixed at Center/Margin
    cv::Rect roiA(margin, margin, cropSize, cropSize);
    cv::Mat matA_crop = matA_full(roiA);
    
    // Copy Template to Pinned Memory once
    // copyTo handles potential non-continuity of ROI, but we need strictly contiguous for memcpy if we use bytes.
    // Better to loop row-by-row or clone.
    if (!matA_crop.isContinuous()) matA_crop = matA_crop.clone();
    memcpy(ptrA_crop, matA_crop.data, cropPixels * sizeof(uchar));

    // 3. CPU Search Loop
    std::cout << "Starting CPU Search..." << std::endl;
    auto startSearchCPU = std::chrono::high_resolution_clock::now();

    float maxMI_CPU = -1e9;
    int bestX_CPU = -1;
    int bestY_CPU = -1;
    std::vector<std::vector<float>> miMapCPU(searchDim, std::vector<float>(searchDim));

    // Ensure template A is continuous for CPU access if not already
    cv::Mat matA_cpu = matA_crop;
    if (!matA_cpu.isContinuous()) matA_cpu = matA_cpu.clone();

    for (int dy = 0; dy < searchDim; ++dy) {
        for (int dx = 0; dx < searchDim; ++dx) {
            cv::Rect roiB(dx, dy, cropSize, cropSize);
            cv::Mat matB_crop = matB_full(roiB);
            
            if (!matB_crop.isContinuous()) matB_crop = matB_crop.clone();
            
            // Compute MI on CPU
            float mi = computeMI_CPU(matA_cpu.data, matB_crop.data, cropSize, cropSize);
            miMapCPU[dy][dx] = mi;

            if (mi > maxMI_CPU) {
                maxMI_CPU = mi;
                bestX_CPU = dx;
                bestY_CPU = dy;
            }
        }
    }
    auto endSearchCPU = std::chrono::high_resolution_clock::now();
    double totalTimeCPU = std::chrono::duration<double, std::milli>(endSearchCPU - startSearchCPU).count();
    
    std::cout << "CPU Search Complete. Time: " << totalTimeCPU << " ms" << std::endl;


    // 4. Initialize CUDA Engine (Method 1: Multi-Stream Sort)
    const int NUM_STREAMS = 8;
    std::cout << "Starting GPU Search (Optimized: Zero-Copy + " << NUM_STREAMS << " Streams)..." << std::endl;
    
    // Create 8 Streams in Main
    std::vector<cudaStream_t> streams(NUM_STREAMS);
    for(int i=0; i<NUM_STREAMS; ++i) {
        Check(cudaStreamCreate(&streams[i]));
    }

    // Variables to store results from Method 1
    float maxMI_GPU = -1e9;
    int bestX_GPU = -1;
    int bestY_GPU = -1;
    double totalTimeGPU = 0.0;
    
    // Optimized Upload
    int fullImgPixels = imageSize * imageSize;
    uchar* ptrA_full = nullptr;
    uchar* ptrB_full = nullptr;
    Check(cudaMallocHost((void**)&ptrA_full, fullImgPixels * sizeof(uchar)));
    Check(cudaMallocHost((void**)&ptrB_full, fullImgPixels * sizeof(uchar)));
    
    // Ensure continuity and copy
    if (!matA_full.isContinuous()) matA_full = matA_full.clone();
    if (!matB_full.isContinuous()) matB_full = matB_full.clone();
    
    memcpy(ptrA_full, matA_full.data, fullImgPixels * sizeof(uchar));
    memcpy(ptrB_full, matB_full.data, fullImgPixels * sizeof(uchar));

    {
        // Create Solver with External Streams
        MutualInfoSortBasedRegistration mi1(cropSize, cropSize, streams);

        // Upload to solver using Stream 0
        mi1.uploadImages(ptrA_full, ptrB_full, imageSize, imageSize, streams[0]);

        // 5. GPU Search Loop (Encapsulated)
        mi1.findBestMatch(searchDim, margin, maxMI_GPU, bestX_GPU, bestY_GPU, totalTimeGPU);
        
    } // mi1 destructor called here (frees its resources but NOT streams)
    
    // Need to calculate these for final output though!
    int shiftX_CPU = bestX_CPU - margin;
    int shiftY_CPU = bestY_CPU - margin;
    int shiftX_GPU = bestX_GPU - margin;
    int shiftY_GPU = bestY_GPU - margin;
    
    Check(cudaFreeHost(ptrA_crop));
    Check(cudaFreeHost(ptrB_crop));
    // 7. Method 2: Histogram-Based
    std::cout << "Starting GPU Method 2 (Histogram-Atomic)..." << std::endl;
    MutualInfoHistBasedRegistration mi2(searchDim);
    
    // Use Stream 0 for Method 2
    cudaStream_t stream2 = streams[0];
    // Check(cudaStreamCreate(&stream2)); // Do NOT create new
    
    // Upload Data for Method 2
    uchar* d_m2_imgA = nullptr;
    uchar* d_m2_imgB = nullptr;
    Check(cudaMalloc(&d_m2_imgA, fullImgPixels));
    Check(cudaMalloc(&d_m2_imgB, fullImgPixels));
    Check(cudaMemcpyAsync(d_m2_imgA, ptrA_full, fullImgPixels, cudaMemcpyHostToDevice, stream2));
    Check(cudaMemcpyAsync(d_m2_imgB, ptrB_full, fullImgPixels, cudaMemcpyHostToDevice, stream2));
    Check(cudaStreamSynchronize(stream2)); // Wait for upload before timing search?
    
    auto startSearchGPU2 = std::chrono::high_resolution_clock::now();
    
    // Run Search (One Call)
    mi2.compute(d_m2_imgA, d_m2_imgB, imageSize, imageSize, cropSize, cropSize, margin, stream2);
    Check(cudaStreamSynchronize(stream2));

    auto endSearchGPU2 = std::chrono::high_resolution_clock::now();
    double totalTimeGPU2 = std::chrono::duration<double, std::milli>(endSearchGPU2 - startSearchGPU2).count();
    
    float maxMI_GPU2 = mi2.getMaxMI();
    int bestX_GPU2 = mi2.getBestX();
    int bestY_GPU2 = mi2.getBestY();
    int shiftX_GPU2 = bestX_GPU2 - margin;
    int shiftY_GPU2 = bestY_GPU2 - margin;
    
    // std::cout << "GPU (Hist) Time: " << totalTimeGPU2 << " ms" << std::endl;
    // std::cout << "Speedup (vs Sort): " << totalTimeGPU / totalTimeGPU2 << "x" << std::endl;

    // Cleanup Method 2
    // Check(cudaStreamDestroy(stream2)); // Do not destroy shared stream
    Check(cudaFree(d_m2_imgA));
    Check(cudaFree(d_m2_imgB));
    
    // Final Cleanup (Moved from above)
    Check(cudaFreeHost(ptrA_full));
    Check(cudaFreeHost(ptrB_full));
    
    // Destroy Streams
    for(int i=0; i<NUM_STREAMS; ++i) {
        Check(cudaStreamDestroy(streams[i]));
    }
    
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Final Comparison:" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;
    
    std::cout << "Performance:" << std::endl;
    std::cout << "  CPU Time:         " << totalTimeCPU << " ms (" << totalTimeCPU / (searchDim * searchDim) << " ms/step)" << std::endl;
    std::cout << "  GPU (Sort) Time:  " << totalTimeGPU << " ms (" << totalTimeGPU / (searchDim * searchDim) << " ms/step)" << std::endl;
    std::cout << "  GPU (Hist) Time:  " << totalTimeGPU2 << " ms" << std::endl;
    std::cout << "  Speedup (Sort vs CPU):  " << totalTimeCPU / totalTimeGPU << "x" << std::endl;
    std::cout << "  Speedup (Hist vs CPU):  " << totalTimeCPU / totalTimeGPU2 << "x" << std::endl;
    std::cout << "  Speedup (Hist vs Sort): " << totalTimeGPU / totalTimeGPU2 << "x" << std::endl;
    
    std::cout << "\nAccuracy:" << std::endl;
    std::cout << "  CPU Max MI:        " << maxMI_CPU << " [" << shiftX_CPU << ", " << shiftY_CPU << "]" << std::endl;
    std::cout << "  GPU (Sort) Max MI: " << maxMI_GPU << " [" << shiftX_GPU << ", " << shiftY_GPU << "]" << std::endl;
    std::cout << "  GPU (Hist) Max MI: " << maxMI_GPU2 << " [" << shiftX_GPU2 << ", " << shiftY_GPU2 << "]" << std::endl;

    if (abs(maxMI_GPU - maxMI_GPU2) < 1e-3 && shiftX_GPU == shiftX_GPU2 && shiftY_GPU == shiftY_GPU2) {
        std::cout << "  [PASS] Method 2 matches Method 1!" << std::endl;
    } else {
        std::cout << "  [FAIL] Method 2 mismatch!" << std::endl;
    }
    return 0;
}

float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height) {
    int totalPixels = width * height;
    
    // 1. Joint Histogram
    // Using a 1D vector of size 256*256 to represent 2D histogram
    std::vector<int> jointHist(256 * 256, 0);
    
    for (int i = 0; i < totalPixels; ++i) {
        int valA = imgA[i];
        int valB = imgB[i];
        jointHist[valA + valB * 256]++;
    }

    float entropy = 0.0f;
    float inv = 1.0f / (float)totalPixels;
    for (int i = 0; i < 256*256; i++){
        if (jointHist[i] > 0){
            float probability = (float)jointHist[i] * inv;
            entropy += (-probability) * log(probability);
        }
    }
    return -entropy;
}

float computeFullMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height) {
    int totalPixels = width * height;
    float invTotal = 1.0f / totalPixels;

    std::vector<int> jointHist(256 * 256, 0);
    std::vector<int> histA(256, 0);
    std::vector<int> histB(256, 0);

    // Compute Histograms
    for (int i = 0; i < totalPixels; ++i) {
        int valA = imgA[i];
        int valB = imgB[i];
        jointHist[valA + valB * 256]++;
        histA[valA]++;
        histB[valB]++;
    }

    // Compute Entropies
    float HpAB = 0.0f; // H(A, B)
    for (int i = 0; i < 256 * 256; ++i) {
        if (jointHist[i] > 0) {
            float p = (float)jointHist[i] * invTotal;
            HpAB -= p * log(p);
        }
    }

    float HpA = 0.0f; // H(A)
    for (int i = 0; i < 256; ++i) {
        if (histA[i] > 0) {
            float p = (float)histA[i] * invTotal;
            HpA -= p * log(p);
        }
    }

    float HpB = 0.0f; // H(B)
    for (int i = 0; i < 256; ++i) {
        if (histB[i] > 0) {
            float p = (float)histB[i] * invTotal;
            HpB -= p * log(p);
        }
    }

    // MI(A, B) = H(A) + H(B) - H(A, B)
    return HpA + HpB - HpAB;
}