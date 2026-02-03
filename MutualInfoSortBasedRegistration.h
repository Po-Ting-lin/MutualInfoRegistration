#pragma once
#include "utils.h"
#include <cuda_runtime.h>
#include <vector>

// CPU implementation of Mutual Information
// Inputs: 
//   imgA, imgB: pointers to 8-bit image data (row-major)
//   width, height: dimensions of the images
// Returns: Mutual Information value (float)
float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);

class MutualInfoSortBasedRegistration {
public:
    static const int MAX_SEARCH_DIM = 256;
    MutualInfoSortBasedRegistration(int cropW, int cropH, const std::vector<cudaStream_t>& externalStreams);
    ~MutualInfoSortBasedRegistration();

    // Upload full images once for the search
    void uploadImages(const uchar* fullImgA, const uchar* fullImgB, int width, int height, cudaStream_t stream);

    // Run the search pipeline
    // output: maxMI, bestX (in full img coords), bestY (in full img coords), timeMs
    void findBestMatch(int searchDim, int margin, float& maxMI, int& bestX, int& bestY, double& timeMs);

private:
    int cropWidth;
    int cropHeight;

    int totalPixels; // cropW * cropH

    // Shared Resources (Full Images on Device)
    uchar* d_full_imgA = nullptr;
    uchar* d_full_imgB = nullptr;
    int fullWidth = 0;
    int fullHeight = 0;

    // Per-Stream Resources
    std::vector<cudaStream_t> streams;
    
    // We allocate separate memory for each stream to avoid race conditions
    // Arrays of pointers (size = numStreams)
    std::vector<unsigned short*> d_J;
    std::vector<unsigned short*> d_J_aux;
    std::vector<unsigned short*> d_unique_keys;
    std::vector<int*> d_counts;
    std::vector<int*> d_num_runs;
    std::vector<float*> d_entropy_terms;
    std::vector<void*> d_temp_storage;
    
    // Host memory for results
    // Removed old per-stream results

    // Batch Result Storage
    float* d_all_results = nullptr;
    float* h_all_results = nullptr;
    size_t all_results_capacity = 0;

    size_t temp_storage_bytes = 0;

    // Helper to free all resources
    void cleanup();
};
