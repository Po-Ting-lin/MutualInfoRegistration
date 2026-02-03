#include "MutualInfoSortBasedRegistration.h"
#include <vector>
#include <cmath>
#include <iostream>

using namespace std;

float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height) {
    int totalPixels = width * height;
    
    // 1. Joint Histogram
    // Using a 1D vector of size 256*256 to represent 2D histogram
    vector<int> jointHist(256 * 256, 0);
    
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
