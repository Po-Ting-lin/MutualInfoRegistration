#ifndef MUTUAL_INFO_HIST_BASED_REGISTRATION_H
#define MUTUAL_INFO_HIST_BASED_REGISTRATION_H

#include <cuda_runtime.h>
#include <vector>

typedef unsigned char uchar;

class MutualInfoHistBasedRegistration {
public:
    MutualInfoHistBasedRegistration(int searchDim);
    ~MutualInfoHistBasedRegistration();

    // Compute MI for all shifts in searchDim x searchDim
    // fullImgA/B: full resolution images on Device
    // outerW/H: dimensions of full images
    // imgW/H: dimensions of the crop (ROI)
    // margin: top-left margin of the template in A
    void compute(const uchar* d_fullImgA, const uchar* d_fullImgB, 
                 int fullW, int fullH, 
                 int cropW, int cropH, 
                 int margin, 
                 cudaStream_t stream = 0);
    
    float getMaxMI() const { return maxMI; }
    int getBestX() const { return bestX; }
    int getBestY() const { return bestY; }
    float getElapsed() const { return elapsedTime; }

private:
    int searchDim;
    int numBins;
    
    // Device Memory
    unsigned int* d_histogramBuffer; // Size: searchDim*searchDim * 256*256
    float* d_entropyBuffer;   // Size: searchDim*searchDim
    
    // CUB Temp Storage
    void* d_temp_storage;
    size_t temp_storage_bytes;
    
    // Results on Device
    struct KeyValuePair {
        int key;   // Index (0 to searchDim*searchDim-1)
        float value; // MI value
    };
    KeyValuePair* d_argmax_out;

    // Results on Host
    float maxMI;
    int bestX;
    int bestY;
    float elapsedTime;
};

#endif // MUTUAL_INFO_HIST_BASED_REGISTRATION_H
