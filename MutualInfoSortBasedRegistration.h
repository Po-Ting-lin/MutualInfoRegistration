#pragma once
#include "utils.h"
#include <cuda_runtime.h>
#include <vector>

class MutualInfoSortBasedRegistration {
public:
    static const int MAX_SEARCH_DIM = 256;

    MutualInfoSortBasedRegistration(int cropW, int cropH, const std::vector<cudaStream_t>& externalStreams);
    ~MutualInfoSortBasedRegistration();

    void uploadImages(const uchar* fullImgA, const uchar* fullImgB, int width, int height, cudaStream_t stream);
    void findBestMatch(int searchDim, int margin, float& maxMI, int& bestX, int& bestY, double& timeMs);

private:
    int cropWidth, cropHeight, totalPixels;
    int fullWidth = 0, fullHeight = 0;

    // Full images on device
    uchar* d_full_imgA = nullptr;
    uchar* d_full_imgB = nullptr;

    // Batch buffers (lazy-allocated in findBestMatch based on actual searchDim)
    unsigned short* d_J_batch     = nullptr;  // [totalSteps * totalPixels]
    unsigned short* d_J_batch_aux = nullptr;  // double-buffer for radix sort
    int*            d_offsets      = nullptr;  // [totalSteps + 1] segment offsets
    float*          d_entropy      = nullptr;  // [totalSteps] per-shift entropy
    float*          h_entropy      = nullptr;  // pinned host copy

    int    allocated_totalSteps  = 0;
    void*  d_temp_storage        = nullptr;
    size_t temp_storage_bytes    = 0;

    cudaStream_t mainStream;

    void allocateBatchBuffers(int totalSteps);
    void cleanup();

    void launchJointMapping(int searchDim, int margin);
    const unsigned short* launchSegmentedSort();
    void launchEntropyKernel(const unsigned short* sortedKeys);
    void findArgmax(int totalSteps, int searchDim, float& maxMI, int& bestX, int& bestY);
};
