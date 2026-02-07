#include <vector>
#include <opencv2/opencv.hpp>
#include "MutualInfoSortBasedRegistration.h"
#include "MutualInfoHistBasedRegistration.h"
#include "MutualInfoHist2BasedRegistration.h"

float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);
float computeFullMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);

void runCPUSearch(int searchDim, int cropSize, const cv::Mat& matA_crop, const cv::Mat& matB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
bool loadAndResizeImages(int imageSize, cv::Mat& matA_full, cv::Mat& matB_full);
void preparePinnedMemory(int imageSize, const cv::Mat& matA_full, const cv::Mat& matB_full, uchar*& ptrA_full, uchar*& ptrB_full);
void runMethod1(int cropSize, int imageSize, int searchDim, int margin, const std::vector<cudaStream_t>& streams, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runMethod2(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runMethod3(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
void printComparison(int searchDim, int margin, float maxMI_CPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, float maxMI_GPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU, float maxMI_GPU2, int bestX_GPU2, int bestY_GPU2, double totalTimeGPU2, float maxMI_GPU3, int bestX_GPU3, int bestY_GPU3, double totalTimeGPU3);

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
    cv::Mat matA_full, matB_full;
    if (!loadAndResizeImages(imageSize, matA_full, matB_full)) {
        return -1;
    }

    // 2. Prepare Pinned Memory for Full Images (Used by GPU methods)
    uchar* ptrA_full = nullptr;
    uchar* ptrB_full = nullptr;
    preparePinnedMemory(imageSize, matA_full, matB_full, ptrA_full, ptrB_full);

    // Define ROI for Template (ImgA) - Fixed at Center/Margin
    cv::Rect roiA(margin, margin, cropSize, cropSize);
    cv::Mat matA_crop = matA_full(roiA);
    
    // Ensure continuity for CPU usage
    if (!matA_crop.isContinuous()) matA_crop = matA_crop.clone();

    // 3. CPU Search Loop
    float maxMI_CPU;
    int bestX_CPU;
    int bestY_CPU;
    double totalTimeCPU;
    runCPUSearch(searchDim, cropSize, matA_crop, matB_full, maxMI_CPU, bestX_CPU, bestY_CPU, totalTimeCPU);

    // 4. Initialize CUDA Engine (Method 1: Multi-Stream Sort)
    const int NUM_STREAMS = 8;
    std::cout << "Starting GPU Search (Optimized: Zero-Copy + " << NUM_STREAMS << " Streams)..." << std::endl;
    
    // Create 8 Streams in Main
    std::vector<cudaStream_t> streams(NUM_STREAMS);
    for(int i=0; i<NUM_STREAMS; ++i) {
        Check(cudaStreamCreate(&streams[i]));
    }

    // 5. Run Method 1 (Sort-Based)
    float maxMI_GPU;
    int bestX_GPU;
    int bestY_GPU;
    double totalTimeGPU;
    runMethod1(cropSize, imageSize, searchDim, margin, streams, ptrA_full, ptrB_full, maxMI_GPU, bestX_GPU, bestY_GPU, totalTimeGPU);

    // 6. Run Method 2 (Histogram-Based)
    std::cout << "Starting GPU Method 2 (Histogram-Atomic)..." << std::endl;
    float maxMI_GPU2;
    int bestX_GPU2;
    int bestY_GPU2;
    double totalTimeGPU2;
    runMethod2(imageSize, searchDim, cropSize, margin, streams[0], ptrA_full, ptrB_full, maxMI_GPU2, bestX_GPU2, bestY_GPU2, totalTimeGPU2);

    // 7. Run Method 3 (Histogram-Atomic-Optimized?)
    std::cout << "Starting GPU Method 3 (Histogram-Atomic-v2)..." << std::endl;
    float maxMI_GPU3;
    int bestX_GPU3;
    int bestY_GPU3;
    double totalTimeGPU3;
    runMethod3(imageSize, searchDim, cropSize, margin, streams[0], ptrA_full, ptrB_full, maxMI_GPU3, bestX_GPU3, bestY_GPU3, totalTimeGPU3);

    // 7. Cleanup
    Check(cudaFreeHost(ptrA_full));
    Check(cudaFreeHost(ptrB_full));
    
    // Destroy Streams
    for(int i=0; i<NUM_STREAMS; ++i) {
        Check(cudaStreamDestroy(streams[i]));
    }
    
    // 8. Comparison
    printComparison(searchDim, margin, 
                    maxMI_CPU, bestX_CPU, bestY_CPU, totalTimeCPU,
                    maxMI_GPU, bestX_GPU, bestY_GPU, totalTimeGPU,
                    maxMI_GPU2, bestX_GPU2, bestY_GPU2, totalTimeGPU2,
                    maxMI_GPU3, bestX_GPU3, bestY_GPU3, totalTimeGPU3);

    return 0;
}

bool loadAndResizeImages(int imageSize, cv::Mat& matA_full, cv::Mat& matB_full) {
    std::string imgPath1 = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img1.png";
    std::string imgPath2 = "/home/ptl/project/CudaProjects/MutualInfoRegistration/img2.png";
    
    matA_full = cv::imread(imgPath1, cv::IMREAD_GRAYSCALE);
    matB_full = cv::imread(imgPath2, cv::IMREAD_GRAYSCALE);

    if (matA_full.empty() || matB_full.empty()) {
        std::cerr << "Error: Could not load images." << std::endl;
        // Fallback for relative path
         matA_full = cv::imread("img1.png", cv::IMREAD_GRAYSCALE);
         matB_full = cv::imread("img2.png", cv::IMREAD_GRAYSCALE);
         if (matA_full.empty()) return false;
    }

    cv::resize(matA_full, matA_full, cv::Size(imageSize, imageSize));
    cv::resize(matB_full, matB_full, cv::Size(imageSize, imageSize));
    return true;
}

void preparePinnedMemory(int imageSize, const cv::Mat& matA_full, const cv::Mat& matB_full, uchar*& ptrA_full, uchar*& ptrB_full) {
    int fullImgPixels = imageSize * imageSize;
    Check(cudaMallocHost((void**)&ptrA_full, fullImgPixels * sizeof(uchar)));
    Check(cudaMallocHost((void**)&ptrB_full, fullImgPixels * sizeof(uchar)));
    
    // Ensure continuity and copy (although inputs should be continuous after resize/load, good to be safe)
    cv::Mat A = matA_full;
    cv::Mat B = matB_full;
    if (!A.isContinuous()) A = A.clone();
    if (!B.isContinuous()) B = B.clone();
    
    memcpy(ptrA_full, A.data, fullImgPixels * sizeof(uchar));
    memcpy(ptrB_full, B.data, fullImgPixels * sizeof(uchar));
}

void runMethod1(int cropSize, int imageSize, int searchDim, int margin, const std::vector<cudaStream_t>& streams, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    maxMI = -1e9;
    bestX = -1;
    bestY = -1;
    totalTime = 0.0;

    // Create Solver with External Streams
    MutualInfoSortBasedRegistration mi1(cropSize, cropSize, streams);

    // Upload to solver using Stream 0
    mi1.uploadImages(ptrA_full, ptrB_full, imageSize, imageSize, streams[0]);

    // GPU Search Loop
    mi1.findBestMatch(searchDim, margin, maxMI, bestX, bestY, totalTime);
}

void runMethod2(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    MutualInfoHistBasedRegistration mi2(searchDim);
    
    int fullImgPixels = imageSize * imageSize;
    uchar* d_m2_imgA = nullptr;
    uchar* d_m2_imgB = nullptr;
    Check(cudaMalloc(&d_m2_imgA, fullImgPixels));
    Check(cudaMalloc(&d_m2_imgB, fullImgPixels));
    Check(cudaMemcpyAsync(d_m2_imgA, ptrA_full, fullImgPixels, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_m2_imgB, ptrB_full, fullImgPixels, cudaMemcpyHostToDevice, stream));
    Check(cudaStreamSynchronize(stream)); 
    
    auto startSearch = std::chrono::high_resolution_clock::now();
    
    // Run Search
    mi2.compute(d_m2_imgA, d_m2_imgB, imageSize, imageSize, cropSize, cropSize, margin, stream);
    Check(cudaStreamSynchronize(stream));

    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();
    
    maxMI = mi2.getMaxMI();
    bestX = mi2.getBestX();
    bestY = mi2.getBestY();

    Check(cudaFree(d_m2_imgA));
    Check(cudaFree(d_m2_imgB));
}

void runMethod3(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    MutualInfoHist2BasedRegistration mi3(searchDim);
    
    int fullImgPixels = imageSize * imageSize;
    uchar* d_m3_imgA = nullptr;
    uchar* d_m3_imgB = nullptr;
    Check(cudaMalloc(&d_m3_imgA, fullImgPixels));
    Check(cudaMalloc(&d_m3_imgB, fullImgPixels));
    Check(cudaMemcpyAsync(d_m3_imgA, ptrA_full, fullImgPixels, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_m3_imgB, ptrB_full, fullImgPixels, cudaMemcpyHostToDevice, stream)); // Method 3 also needs images on device
    Check(cudaStreamSynchronize(stream)); 
    
    auto startSearch = std::chrono::high_resolution_clock::now();
    
    // Run Search
    mi3.compute(d_m3_imgA, d_m3_imgB, imageSize, imageSize, cropSize, cropSize, margin, stream);
    Check(cudaStreamSynchronize(stream));

    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();
    
    maxMI = mi3.getMaxMI();
    bestX = mi3.getBestX();
    bestY = mi3.getBestY();

    Check(cudaFree(d_m3_imgA));
    Check(cudaFree(d_m3_imgB));
}

void printComparison(int searchDim, int margin, float maxMI_CPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, float maxMI_GPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU, float maxMI_GPU2, int bestX_GPU2, int bestY_GPU2, double totalTimeGPU2, float maxMI_GPU3, int bestX_GPU3, int bestY_GPU3, double totalTimeGPU3) {
    int shiftX_CPU = bestX_CPU - margin;
    int shiftY_CPU = bestY_CPU - margin;
    int shiftX_GPU = bestX_GPU - margin;
    int shiftY_GPU = bestY_GPU - margin;
    int shiftX_GPU2 = bestX_GPU2 - margin;
    int shiftY_GPU2 = bestY_GPU2 - margin;
    int shiftX_GPU3 = bestX_GPU3 - margin;
    int shiftY_GPU3 = bestY_GPU3 - margin;

    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Final Comparison:" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;
    
    std::cout << "Performance:" << std::endl;
    std::cout << "  CPU Time:         " << totalTimeCPU << " ms (" << totalTimeCPU / (searchDim * searchDim) << " ms/step)" << std::endl;
    std::cout << "  GPU (Sort) Time:  " << totalTimeGPU << " ms (" << totalTimeGPU / (searchDim * searchDim) << " ms/step)" << std::endl;
    std::cout << "  GPU (Hist) Time:  " << totalTimeGPU2 << " ms" << std::endl;
    std::cout << "  GPU (Hist2) Time: " << totalTimeGPU3 << " ms" << std::endl;
    std::cout << "  Speedup (Sort vs CPU):  " << totalTimeCPU / totalTimeGPU << "x" << std::endl;
    std::cout << "  Speedup (Hist vs CPU):  " << totalTimeCPU / totalTimeGPU2 << "x" << std::endl;
    std::cout << "  Speedup (Hist2 vs CPU): " << totalTimeCPU / totalTimeGPU3 << "x" << std::endl;
    
    std::cout << "\nAccuracy:" << std::endl;
    std::cout << "  CPU Max MI:        " << maxMI_CPU << " [" << shiftX_CPU << ", " << shiftY_CPU << "]" << std::endl;
    std::cout << "  GPU (Sort) Max MI: " << maxMI_GPU << " [" << shiftX_GPU << ", " << shiftY_GPU << "]" << std::endl;
    std::cout << "  GPU (Hist) Max MI: " << maxMI_GPU2 << " [" << shiftX_GPU2 << ", " << shiftY_GPU2 << "]" << std::endl;
    std::cout << "  GPU (Hist2) Max MI: " << maxMI_GPU3 << " [" << shiftX_GPU3 << ", " << shiftY_GPU3 << "]" << std::endl;

    bool match1 = (abs(maxMI_GPU - maxMI_GPU2) < 1e-3 && shiftX_GPU == shiftX_GPU2 && shiftY_GPU == shiftY_GPU2);
    bool match2 = (abs(maxMI_GPU - maxMI_GPU3) < 1e-3 && shiftX_GPU == shiftX_GPU3 && shiftY_GPU == shiftY_GPU3);
    
    if (match1) {
        std::cout << "  [PASS] Method 2 matches Method 1!" << std::endl;
    } else {
        std::cout << "  [FAIL] Method 2 mismatch!" << std::endl;
    }
    
    if (match2) {
        std::cout << "  [PASS] Method 3 matches Method 1!" << std::endl;
    } else {
        std::cout << "  [FAIL] Method 3 mismatch!" << std::endl;
    }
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

void runCPUSearch(int searchDim, int cropSize, const cv::Mat& matA_crop, const cv::Mat& matB_full, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    std::cout << "Starting CPU Search..." << std::endl;
    auto startSearchCPU = std::chrono::high_resolution_clock::now();

    maxMI = -1e9;
    bestX = -1;
    bestY = -1;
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

            if (mi > maxMI) {
                maxMI = mi;
                bestX = dx;
                bestY = dy;
            }
        }
    }
    auto endSearchCPU = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearchCPU - startSearchCPU).count();
    
    std::cout << "CPU Search Complete. Time: " << totalTime << " ms" << std::endl;

    // printf("MI Map:\n");
    // for (int dy = 0; dy < searchDim; ++dy) {
    //     for (int dx = 0; dx < searchDim; ++dx) {
    //         printf("%.4f ", miMapCPU[dy][dx]);
    //     }
    //     printf("\n");
    // }
}