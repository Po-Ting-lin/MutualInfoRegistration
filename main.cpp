#include <vector>
#include <cmath>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "MutualInfoSortBasedRegistration.h"
#include "MutualInfoHistBasedRegistration.h"
#include "MutualInfoHist2BasedRegistration.h"
#include "NormalizedGradientFieldFFTRegistration.h"
#include "CrossMutualInformationFFTRegistration.h"
#include "CorrelationRatioRegistration.h"

float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);
float computeFullMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);

void runCPUSearch(int searchDim, int cropSize, const cv::Mat& matA_crop, const cv::Mat& matB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
bool loadAndResizeImages(int imageSize, cv::Mat& matA_full, cv::Mat& matB_full);
void preparePinnedMemory(int imageSize, const cv::Mat& matA_full, const cv::Mat& matB_full, uchar*& ptrA_full, uchar*& ptrB_full);
void runMethod1(int cropSize, int imageSize, int searchDim, int margin, const std::vector<cudaStream_t>& streams, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
bool runMethod2(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runMethod3(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runCPUNGFSearch(int searchDim, int cropSize, int margin, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxNGF, int& bestX, int& bestY, double& totalTime);
void runMethod4(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxNGF, int& bestX, int& bestY, double& totalTime);
void runCPUCMIFSearch(int searchDim, int cropSize, int margin, int numBins, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runMethod5(int imageSize, int searchDim, int cropSize, int margin, int numBins, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxMI, int& bestX, int& bestY, double& totalTime);
void runCPUCRSearch(int searchDim, int cropSize, int margin, int numBins, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxCR, int& bestX, int& bestY, double& totalTime);
void runMethod6(int imageSize, int searchDim, int cropSize, int margin, int numBins, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxCR, int& bestX, int& bestY, double& totalTime);
void printComparison(int searchDim, int margin, float maxMI_CPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, float maxMI_GPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU, bool method2Ok, float maxMI_GPU2, int bestX_GPU2, int bestY_GPU2, double totalTimeGPU2, float maxMI_GPU3, int bestX_GPU3, int bestY_GPU3, double totalTimeGPU3);
void printScoreMapComparison(int methodIdx, const std::string& metric, const std::string& gpuName, int margin, const std::vector<float>& scoreMapCPU, float maxScoreCPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, const std::vector<float>& scoreMapGPU, float maxScoreGPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU);

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./MutualInfoRegistration <image_size> <search_dim> [cmif_bins, default 16] [cr_bins, default 32]" << std::endl;
        return -1;
    }

    int imageSize = std::atoi(argv[1]);
    int searchDim = std::atoi(argv[2]);
    int cmifBins = argc > 3 ? std::atoi(argv[3]) : 16;
    int crBins = argc > 4 ? std::atoi(argv[4]) : 32;

    if (imageSize < 1){
        std::cerr << "Error: image_size must be positive." << std::endl;
        return -1;
    }
    if (searchDim < 1 || searchDim % 2 == 0){
        std::cerr << "Error: search_dim must be a positive odd number." << std::endl;
        return -1;
    }
    if (cmifBins < 2 || cmifBins > 256){
        std::cerr << "Error: cmif_bins must be in [2, 256]." << std::endl;
        return -1;
    }
    if (crBins < 2 || crBins > 256){
        std::cerr << "Error: cr_bins must be in [2, 256]." << std::endl;
        return -1;
    }

    int margin = searchDim / 2;
    int cropSize = imageSize - 2 * margin;

    if (cropSize < 1){
        std::cerr << "Error: image_size too small for search_dim (crop size would be " << cropSize << ")." << std::endl;
        return -1;
    }

    std::cout << "Registration Config:" << std::endl;
    std::cout << "  Image Size: " << imageSize << "x" << imageSize << std::endl;
    std::cout << "  Search Dim: " << searchDim << "x" << searchDim << std::endl;
    std::cout << "  Crop Size:  " << cropSize << "x" << cropSize << std::endl;
    std::cout << "  Margin:     " << margin << std::endl;
    std::cout << "  CMIF Bins:  " << cmifBins << std::endl;
    std::cout << "  CR Bins:    " << crBins << std::endl;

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
    bool method2Ok = runMethod2(imageSize, searchDim, cropSize, margin, streams[0], ptrA_full, ptrB_full, maxMI_GPU2, bestX_GPU2, bestY_GPU2, totalTimeGPU2);

    // 7. Run Method 3 (Histogram-Atomic-Optimized?)
    std::cout << "Starting GPU Method 3 (Histogram-Atomic-v2)..." << std::endl;
    float maxMI_GPU3;
    int bestX_GPU3;
    int bestY_GPU3;
    double totalTimeGPU3;
    runMethod3(imageSize, searchDim, cropSize, margin, streams[0], ptrA_full, ptrB_full, maxMI_GPU3, bestX_GPU3, bestY_GPU3, totalTimeGPU3);

    // 8. Run NGF on CPU (reference for Method 4) and Method 4 (NGF with cuFFT)
    std::vector<float> scoreMapNGF_CPU;
    float maxNGF_CPU;
    int bestX_NGF_CPU;
    int bestY_NGF_CPU;
    double totalTimeNGF_CPU;
    runCPUNGFSearch(searchDim, cropSize, margin, matA_full, matB_full, scoreMapNGF_CPU, maxNGF_CPU, bestX_NGF_CPU, bestY_NGF_CPU, totalTimeNGF_CPU);

    std::cout << "Starting GPU Method 4 (NGF-FFT)..." << std::endl;
    std::vector<float> scoreMapNGF_GPU;
    float maxNGF_GPU;
    int bestX_NGF_GPU;
    int bestY_NGF_GPU;
    double totalTimeNGF_GPU;
    runMethod4(imageSize, searchDim, cropSize, margin, streams[0], ptrA_full, ptrB_full, scoreMapNGF_GPU, maxNGF_GPU, bestX_NGF_GPU, bestY_NGF_GPU, totalTimeNGF_GPU);

    // 9. Run CMIF on CPU (reference for Method 5) and Method 5 (CMIF with cuFFT)
    std::vector<float> scoreMapCMIF_CPU;
    float maxCMIF_CPU;
    int bestX_CMIF_CPU;
    int bestY_CMIF_CPU;
    double totalTimeCMIF_CPU;
    runCPUCMIFSearch(searchDim, cropSize, margin, cmifBins, matA_full, matB_full, scoreMapCMIF_CPU, maxCMIF_CPU, bestX_CMIF_CPU, bestY_CMIF_CPU, totalTimeCMIF_CPU);

    std::cout << "Starting GPU Method 5 (CMIF-FFT)..." << std::endl;
    std::vector<float> scoreMapCMIF_GPU;
    float maxCMIF_GPU;
    int bestX_CMIF_GPU;
    int bestY_CMIF_GPU;
    double totalTimeCMIF_GPU;
    runMethod5(imageSize, searchDim, cropSize, margin, cmifBins, streams[0], ptrA_full, ptrB_full, scoreMapCMIF_GPU, maxCMIF_GPU, bestX_CMIF_GPU, bestY_CMIF_GPU, totalTimeCMIF_GPU);

    // 10. Run CR on CPU (reference for Method 6) and Method 6 (CR)
    std::vector<float> scoreMapCR_CPU;
    float maxCR_CPU;
    int bestX_CR_CPU;
    int bestY_CR_CPU;
    double totalTimeCR_CPU;
    runCPUCRSearch(searchDim, cropSize, margin, crBins, matA_full, matB_full, scoreMapCR_CPU, maxCR_CPU, bestX_CR_CPU, bestY_CR_CPU, totalTimeCR_CPU);

    std::cout << "Starting GPU Method 6 (CR)..." << std::endl;
    std::vector<float> scoreMapCR_GPU;
    float maxCR_GPU;
    int bestX_CR_GPU;
    int bestY_CR_GPU;
    double totalTimeCR_GPU;
    runMethod6(imageSize, searchDim, cropSize, margin, crBins, streams[0], ptrA_full, ptrB_full, scoreMapCR_GPU, maxCR_GPU, bestX_CR_GPU, bestY_CR_GPU, totalTimeCR_GPU);

    // 11. Cleanup
    Check(cudaFreeHost(ptrA_full));
    Check(cudaFreeHost(ptrB_full));
    
    // Destroy Streams
    for(int i=0; i<NUM_STREAMS; ++i) {
        Check(cudaStreamDestroy(streams[i]));
    }
    
    // 12. Comparison
    printComparison(searchDim, margin,
                    maxMI_CPU, bestX_CPU, bestY_CPU, totalTimeCPU,
                    maxMI_GPU, bestX_GPU, bestY_GPU, totalTimeGPU,
                    method2Ok, maxMI_GPU2, bestX_GPU2, bestY_GPU2, totalTimeGPU2,
                    maxMI_GPU3, bestX_GPU3, bestY_GPU3, totalTimeGPU3);
    printScoreMapComparison(4, "NGF", "NGF-FFT", margin, scoreMapNGF_CPU, maxNGF_CPU, bestX_NGF_CPU, bestY_NGF_CPU, totalTimeNGF_CPU, scoreMapNGF_GPU, maxNGF_GPU, bestX_NGF_GPU, bestY_NGF_GPU, totalTimeNGF_GPU);
    printScoreMapComparison(5, "CMIF", "CMIF-FFT", margin, scoreMapCMIF_CPU, maxCMIF_CPU, bestX_CMIF_CPU, bestY_CMIF_CPU, totalTimeCMIF_CPU, scoreMapCMIF_GPU, maxCMIF_GPU, bestX_CMIF_GPU, bestY_CMIF_GPU, totalTimeCMIF_GPU);
    printScoreMapComparison(6, "CR", "CR", margin, scoreMapCR_CPU, maxCR_CPU, bestX_CR_CPU, bestY_CR_CPU, totalTimeCR_CPU, scoreMapCR_GPU, maxCR_GPU, bestX_CR_GPU, bestY_CR_GPU, totalTimeCR_GPU);

    return 0;
}

bool loadAndResizeImages(int imageSize, cv::Mat& matA_full, cv::Mat& matB_full) {
    // Resolve image paths relative to the executable's directory
    std::filesystem::path exeDir = std::filesystem::canonical("/proc/self/exe").parent_path();
    std::string imgPath1 = (exeDir / "img1.png").string();
    std::string imgPath2 = (exeDir / "img2.png").string();

    // Try executable directory first, then current working directory
    if (!std::filesystem::exists(imgPath1)){
        imgPath1 = "img1.png";
        imgPath2 = "img2.png";
    }

    matA_full = cv::imread(imgPath1, cv::IMREAD_GRAYSCALE);
    matB_full = cv::imread(imgPath2, cv::IMREAD_GRAYSCALE);

    if (matA_full.empty() || matB_full.empty()){
        std::cerr << "Error: Could not load img1.png / img2.png" << std::endl;
        return false;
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

bool runMethod2(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime){
    try {
        MutualInfoHistBasedRegistration mi2(searchDim, imageSize, imageSize, cropSize, cropSize);

        auto startSearch = std::chrono::high_resolution_clock::now();
        mi2.compute(ptrA_full, ptrB_full, margin, stream);
        Check(cudaStreamSynchronize(stream));
        auto endSearch = std::chrono::high_resolution_clock::now();

        totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();
        maxMI = mi2.getMaxMI();
        bestX = mi2.getBestX();
        bestY = mi2.getBestY();
        return true;
    } catch (const std::runtime_error& e){
        std::cerr << "  [SKIP] Method 2: " << e.what() << std::endl;
        maxMI = 0;
        bestX = 0;
        bestY = 0;
        totalTime = 0;
        return false;
    }
}

void runMethod3(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    // Create Solver with Internal Memory Management
    // Pass HOST pointers directly to COMPUTE
    MutualInfoHist2BasedRegistration mi3(searchDim, imageSize, imageSize, cropSize, cropSize);
    
    auto startSearch = std::chrono::high_resolution_clock::now();
    
    // Run Search
    mi3.compute(ptrA_full, ptrB_full, margin, stream);
    Check(cudaStreamSynchronize(stream));

    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();
    
    maxMI = mi3.getMaxMI();
    bestX = mi3.getBestX();
    bestY = mi3.getBestY();
}

void runMethod4(int imageSize, int searchDim, int cropSize, int margin, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxNGF, int& bestX, int& bestY, double& totalTime) {
    NormalizedGradientFieldFFTRegistration ngf(searchDim, imageSize, imageSize, cropSize, cropSize);

    auto startSearch = std::chrono::high_resolution_clock::now();
    ngf.compute(ptrA_full, ptrB_full, margin, stream);
    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();

    scoreMap.assign(ngf.getScoreMap(), ngf.getScoreMap() + searchDim * searchDim);
    maxNGF = ngf.getMaxNGF();
    bestX = ngf.getBestX();
    bestY = ngf.getBestY();
}

void runMethod5(int imageSize, int searchDim, int cropSize, int margin, int numBins, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    CrossMutualInformationFFTRegistration cmif(searchDim, imageSize, imageSize, cropSize, cropSize, numBins);

    auto startSearch = std::chrono::high_resolution_clock::now();
    cmif.compute(ptrA_full, ptrB_full, margin, stream);
    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();

    scoreMap.assign(cmif.getScoreMap(), cmif.getScoreMap() + searchDim * searchDim);
    maxMI = cmif.getMaxMI();
    bestX = cmif.getBestX();
    bestY = cmif.getBestY();
}

void runMethod6(int imageSize, int searchDim, int cropSize, int margin, int numBins, cudaStream_t stream, uchar* ptrA_full, uchar* ptrB_full, std::vector<float>& scoreMap, float& maxCR, int& bestX, int& bestY, double& totalTime) {
    CorrelationRatioRegistration cr(searchDim, imageSize, imageSize, cropSize, cropSize, numBins);

    auto startSearch = std::chrono::high_resolution_clock::now();
    cr.compute(ptrA_full, ptrB_full, margin, stream);
    auto endSearch = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(endSearch - startSearch).count();

    scoreMap.assign(cr.getScoreMap(), cr.getScoreMap() + searchDim * searchDim);
    std::cout << "  Backend: " << (cr.getBackend() == CorrelationRatioBackend::Spatial ? "spatial" : "FFT") << std::endl;
    maxCR = cr.getMaxCR();
    bestX = cr.getBestX();
    bestY = cr.getBestY();
}

void printComparison(int searchDim, int margin, float maxMI_CPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, float maxMI_GPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU, bool method2Ok, float maxMI_GPU2, int bestX_GPU2, int bestY_GPU2, double totalTimeGPU2, float maxMI_GPU3, int bestX_GPU3, int bestY_GPU3, double totalTimeGPU3){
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
    if (method2Ok){
        std::cout << "  GPU (Hist) Time:  " << totalTimeGPU2 << " ms" << std::endl;
    }
    std::cout << "  GPU (Hist2) Time: " << totalTimeGPU3 << " ms" << std::endl;
    std::cout << "  Speedup (Sort vs CPU):  " << totalTimeCPU / totalTimeGPU << "x" << std::endl;
    if (method2Ok){
        std::cout << "  Speedup (Hist vs CPU):  " << totalTimeCPU / totalTimeGPU2 << "x" << std::endl;
    }
    std::cout << "  Speedup (Hist2 vs CPU): " << totalTimeCPU / totalTimeGPU3 << "x" << std::endl;

    std::cout << "\nAccuracy:" << std::endl;
    std::cout << "  CPU Max MI:        " << maxMI_CPU << " [" << shiftX_CPU << ", " << shiftY_CPU << "]" << std::endl;
    std::cout << "  GPU (Sort) Max MI: " << maxMI_GPU << " [" << shiftX_GPU << ", " << shiftY_GPU << "]" << std::endl;
    if (method2Ok){
        std::cout << "  GPU (Hist) Max MI: " << maxMI_GPU2 << " [" << shiftX_GPU2 << ", " << shiftY_GPU2 << "]" << std::endl;
    }
    std::cout << "  GPU (Hist2) Max MI: " << maxMI_GPU3 << " [" << shiftX_GPU3 << ", " << shiftY_GPU3 << "]" << std::endl;

    if (method2Ok){
        bool match1 = (fabs(maxMI_GPU - maxMI_GPU2) < 1e-3 && shiftX_GPU == shiftX_GPU2 && shiftY_GPU == shiftY_GPU2);
        if (match1){
            std::cout << "  [PASS] Method 2 matches Method 1!" << std::endl;
        } else {
            std::cout << "  [FAIL] Method 2 mismatch!" << std::endl;
        }
    } else {
        std::cout << "  [SKIP] Method 2 (searchDim exceeds limit)" << std::endl;
    }

    bool match2 = (fabs(maxMI_GPU - maxMI_GPU3) < 1e-3 && shiftX_GPU == shiftX_GPU3 && shiftY_GPU == shiftY_GPU3);
    if (match2){
        std::cout << "  [PASS] Method 3 matches Method 1!" << std::endl;
    } else {
        std::cout << "  [FAIL] Method 3 mismatch!" << std::endl;
    }
}

// NGF, CMIF and CR scores are not comparable with the -H(A, B) of Methods 1 to 3, so Methods 4 to 6 are checked against their own CPU references
void printScoreMapComparison(int methodIdx, const std::string& metric, const std::string& gpuName, int margin, const std::vector<float>& scoreMapCPU, float maxScoreCPU, int bestX_CPU, int bestY_CPU, double totalTimeCPU, const std::vector<float>& scoreMapGPU, float maxScoreGPU, int bestX_GPU, int bestY_GPU, double totalTimeGPU) {
    float maxMapDiff = 0.0f;
    for (size_t i = 0; i < scoreMapCPU.size(); ++i) {
        maxMapDiff = std::max(maxMapDiff, std::fabs(scoreMapCPU[i] - scoreMapGPU[i]));
    }

    std::cout << "\n" << metric << " (Method " << methodIdx << "):" << std::endl;
    std::cout << "  CPU (" << metric << ") Time:     " << totalTimeCPU << " ms" << std::endl;
    std::cout << "  GPU (" << gpuName << ") Time: " << totalTimeGPU << " ms" << std::endl;
    std::cout << "  Speedup (" << gpuName << " vs CPU " << metric << "): " << totalTimeCPU / totalTimeGPU << "x" << std::endl;
    std::cout << "  CPU Max " << metric << ":           " << maxScoreCPU << " [" << bestX_CPU - margin << ", " << bestY_CPU - margin << "]" << std::endl;
    std::cout << "  GPU (" << gpuName << ") Max " << metric << ": " << maxScoreGPU << " [" << bestX_GPU - margin << ", " << bestY_GPU - margin << "]" << std::endl;
    std::cout << "  Score map max diff:    " << maxMapDiff << std::endl;

    if (maxMapDiff < 1e-4f && bestX_CPU == bestX_GPU && bestY_CPU == bestY_GPU) {
        std::cout << "  [PASS] Method " << methodIdx << " matches CPU " << metric << "!" << std::endl;
    }
    else {
        std::cout << "  [FAIL] Method " << methodIdx << " mismatch!" << std::endl;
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

// Direct evaluation of the squared NGF similarity: mean of (nA . nB)^2 over the template, n = grad / sqrt(|grad|^2 + eps^2)
void runCPUNGFSearch(int searchDim, int cropSize, int margin, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxNGF, int& bestX, int& bestY, double& totalTime) {
    std::cout << "Starting CPU NGF Search..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    auto computeGradientField = [](const cv::Mat& img) {
        cv::Mat field(img.size(), CV_32FC2);
        auto pixel = [&](int x, int y) { return (x < 0 || x >= img.cols || y < 0 || y >= img.rows) ? 0.0f : img.at<uchar>(y, x) / 255.0f; };
        for (int y = 0; y < img.rows; ++y) {
            for (int x = 0; x < img.cols; ++x) {
                const float gx = 0.5f * (pixel(x + 1, y) - pixel(x - 1, y));
                const float gy = 0.5f * (pixel(x, y + 1) - pixel(x, y - 1));
                const float norm = std::sqrt(gx * gx + gy * gy + 1e-5f * 1e-5f);
                field.at<cv::Vec2f>(y, x) = cv::Vec2f(gx / norm, gy / norm);
            }
        }
        return field;
    };
    const cv::Mat fieldA = computeGradientField(matA_full);
    const cv::Mat fieldB = computeGradientField(matB_full);

    scoreMap.assign(searchDim * searchDim, 0.0f);
    maxNGF = -1e9f;
    bestX = -1;
    bestY = -1;
    for (int dy = 0; dy < searchDim; ++dy) {
        for (int dx = 0; dx < searchDim; ++dx) {
            double sum = 0.0;
            for (int y = 0; y < cropSize; ++y) {
                const cv::Vec2f* rowA = fieldA.ptr<cv::Vec2f>(y + margin) + margin;
                const cv::Vec2f* rowB = fieldB.ptr<cv::Vec2f>(y + dy) + dx;
                float rowSum = 0.0f;
                for (int x = 0; x < cropSize; ++x) {
                    const float dot = rowA[x][0] * rowB[x][0] + rowA[x][1] * rowB[x][1];
                    rowSum += dot * dot;
                }
                sum += rowSum;
            }

            const float score = (float)(sum / ((double)cropSize * cropSize));
            scoreMap[dy * searchDim + dx] = score;
            if (score > maxNGF) {
                maxNGF = score;
                bestX = dx;
                bestY = dy;
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "CPU NGF Search Complete. Time: " << totalTime << " ms" << std::endl;
}

// Direct evaluation of CMIF: k-means quantization, then one joint histogram and I(A, B) = H(A) + H(B) - H(A, B) in bits per shift
void runCPUCMIFSearch(int searchDim, int cropSize, int margin, int numBins, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxMI, int& bestX, int& bestY, double& totalTime) {
    std::cout << "Starting CPU CMIF Search..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    auto quantize = [&](const cv::Mat& img) {
        std::vector<unsigned int> histogram(256, 0);
        for (int y = 0; y < img.rows; ++y) {
            for (int x = 0; x < img.cols; ++x) histogram[img.at<uchar>(y, x)]++;
        }
        const GrayQuantizer quantizer = CrossMutualInformationFFTRegistration::quantizeKMeans(histogram.data(), numBins);
        cv::Mat bins;
        cv::LUT(img, cv::Mat(1, 256, CV_8U, (void*)quantizer.lut), bins);
        return bins;
    };
    const cv::Mat binsA = quantize(matA_full(cv::Rect(margin, margin, cropSize, cropSize)));
    const cv::Mat binsB = quantize(matB_full);

    const double numPixels = (double)cropSize * cropSize;
    auto plog2p = [&](int count) { return count > 0 ? count / numPixels * std::log2(count / numPixels) : 0.0; };

    scoreMap.assign(searchDim * searchDim, 0.0f);
    maxMI = -1e9f;
    bestX = -1;
    bestY = -1;
    for (int dy = 0; dy < searchDim; ++dy) {
        for (int dx = 0; dx < searchDim; ++dx) {
            std::vector<int> histA(numBins, 0), histB(numBins, 0), jointHist(numBins * numBins, 0);
            for (int y = 0; y < cropSize; ++y) {
                const uchar* rowA = binsA.ptr(y);
                const uchar* rowB = binsB.ptr(y + dy) + dx;
                for (int x = 0; x < cropSize; ++x) {
                    histA[rowA[x]]++;
                    histB[rowB[x]]++;
                    jointHist[rowA[x] * numBins + rowB[x]]++;
                }
            }

            double mi = 0.0;
            for (int count : jointHist) mi += plog2p(count);
            for (int count : histA) mi -= plog2p(count);
            for (int count : histB) mi -= plog2p(count);

            scoreMap[dy * searchDim + dx] = (float)mi;
            if (scoreMap[dy * searchDim + dx] > maxMI) {
                maxMI = scoreMap[dy * searchDim + dx];
                bestX = dx;
                bestY = dy;
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "CPU CMIF Search Complete. Time: " << totalTime << " ms" << std::endl;
}

// Direct evaluation of the correlation ratio as Roche et al. define it: 1 - sum(N_i * var(B | bin i of A)) / (N * var(B))
void runCPUCRSearch(int searchDim, int cropSize, int margin, int numBins, const cv::Mat& matA_full, const cv::Mat& matB_full, std::vector<float>& scoreMap, float& maxCR, int& bestX, int& bestY, double& totalTime) {
    std::cout << "Starting CPU CR Search..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    const cv::Mat cropA = matA_full(cv::Rect(margin, margin, cropSize, cropSize));
    std::vector<unsigned int> histogram(256, 0);
    for (int y = 0; y < cropSize; ++y) {
        for (int x = 0; x < cropSize; ++x) histogram[cropA.at<uchar>(y, x)]++;
    }
    const GrayQuantizer quantizer = CrossMutualInformationFFTRegistration::quantizeKMeans(histogram.data(), numBins);
    cv::Mat binsA;
    cv::LUT(cropA, cv::Mat(1, 256, CV_8U, (void*)quantizer.lut), binsA);

    // Sum of squared deviations from the mean
    auto deviation = [](double count, double sum, double sumSq) { return count > 0 ? sumSq - sum * sum / count : 0.0; };

    scoreMap.assign(searchDim * searchDim, 0.0f);
    maxCR = -1e9f;
    bestX = -1;
    bestY = -1;
    for (int dy = 0; dy < searchDim; ++dy) {
        for (int dx = 0; dx < searchDim; ++dx) {
            std::vector<long long> counts(numBins, 0), sums(numBins, 0), sumSqs(numBins, 0);
            for (int y = 0; y < cropSize; ++y) {
                const uchar* rowA = binsA.ptr(y);
                const uchar* rowB = matB_full.ptr(y + dy) + dx;
                for (int x = 0; x < cropSize; ++x) {
                    counts[rowA[x]]++;
                    sums[rowA[x]] += rowB[x];
                    sumSqs[rowA[x]] += rowB[x] * rowB[x];
                }
            }

            double within = 0.0;
            long long count = 0, sum = 0, sumSq = 0;
            for (int c = 0; c < numBins; ++c) {
                within += deviation((double)counts[c], (double)sums[c], (double)sumSqs[c]);
                count += counts[c];
                sum += sums[c];
                sumSq += sumSqs[c];
            }
            const double total = deviation((double)count, (double)sum, (double)sumSq);

            scoreMap[dy * searchDim + dx] = total > 0.0 ? (float)(1.0 - within / total) : 0.0f;
            if (scoreMap[dy * searchDim + dx] > maxCR) {
                maxCR = scoreMap[dy * searchDim + dx];
                bestX = dx;
                bestY = dy;
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    totalTime = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "CPU CR Search Complete. Time: " << totalTime << " ms" << std::endl;
}
