// Compares the MI methods (CMIF with 16 bins included) with CR (32 bins) and NGF-FFT.
//   accuracy:   recovery rate of a known shift on 256x256 and 128x128 patches of the MR pair (T1 / PD)
//   throughput: median time of repeated warm runs, image upload included
// Usage: ./build/CompareMethods [accuracy|throughput]   (run in the repo root, default: both)
#include <climits>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "MutualInfoSortBasedRegistration.h"
#include "MutualInfoHistBasedRegistration.h"
#include "MutualInfoHist2BasedRegistration.h"
#include "NormalizedGradientFieldFFTRegistration.h"
#include "CrossMutualInformationFFTRegistration.h"
#include "CorrelationRatioRegistration.h"

// Offset between img1-2048.png and img2-2048.png, taken from the MI peak at full resolution (NGF peaks 1 px away, at (42, 17)).
// It is removed before the 4x downsampling, which leaves an uncertainty of 0.25 px in the "Real T1/PD" rows.
const int PAIR_OFFSET_X = 43;
const int PAIR_OFFSET_Y = 17;
const int DOWNSAMPLE = 4;

const int CMIF_BINS = 16;
const int CR_BINS = 32;

const int NUM_METHODS = 6;
const int NUM_MI_METHODS = 4; // the first ones
const char* METHOD_NAMES[NUM_METHODS] = {"MI Sort", "MI Hist", "MI Hist2", "CMIF-FFT", "CR", "NGF-FFT"};

// Returns the best shift in [-margin, margin]
typedef std::function<cv::Point(const uchar* h_imgA, const uchar* h_imgB)> RegistrationFn;

struct Scenario {
    const char* name;
    bool realPair;      // B comes from the PD image instead of the T1 image
    bool invert;        // B = 255 - B
    bool nonMonotonic;  // B = triangle-wave remapping of B
    float minGain;      // smooth multiplicative field on B in [minGain, 1], 1 = off
    float noiseSigma;   // independent Gaussian noise on A and B
    float blurSigma;    // Gaussian smoothing of A and B before registration, 0 = off
};

const Scenario SCENARIOS[] = {
    {"Same contrast, noise 5", false, false, false, 1.0f, 5.0f, 0.0f},
    {"Inverted contrast, noise 5", false, true, false, 1.0f, 5.0f, 0.0f},
    {"Non-monotonic remap, noise 5", false, false, true, 1.0f, 5.0f, 0.0f},
    {"Same contrast, bias field, noise 5", false, false, false, 0.3f, 5.0f, 0.0f},
    {"Same contrast, noise 25", false, false, false, 1.0f, 25.0f, 0.0f},
    {"Same contrast, noise 25, smoothed", false, false, false, 1.0f, 25.0f, 2.0f},
    {"Real T1/PD", true, false, false, 1.0f, 0.0f, 0.0f},
    {"Real T1/PD, bias field", true, false, false, 0.3f, 0.0f, 0.0f},
    {"Real T1/PD, noise 15", true, false, false, 1.0f, 15.0f, 0.0f},
    {"Real T1/PD, noise 15, smoothed", true, false, false, 1.0f, 15.0f, 2.0f},
};

struct PinnedImage {
    uchar* h_data = nullptr;
    explicit PinnedImage(size_t numBytes) { Check(cudaMallocHost(&h_data, numBytes)); }
    ~PinnedImage() { Check(cudaFreeHost(h_data)); }
    PinnedImage(const PinnedImage&) = delete;
    PinnedImage& operator=(const PinnedImage&) = delete;
    void set(const cv::Mat& img) {
        for (int y = 0; y < img.rows; ++y) memcpy(h_data + (size_t)y * img.cols, img.ptr(y), img.cols);
    }
};

template <typename T>
RegistrationFn wrapCompute(std::shared_ptr<T> method, int margin, cudaStream_t stream) {
    return [=](const uchar* h_imgA, const uchar* h_imgB) {
        method->compute(h_imgA, h_imgB, margin, stream);
        return cv::Point(method->getBestX() - margin, method->getBestY() - margin);
    };
}

// Returns an empty function when the method cannot run this configuration
RegistrationFn createMethod(int methodIdx, int imageSize, int searchDim, const std::vector<cudaStream_t>& streams) {
    const int margin = searchDim / 2;
    const int cropSize = imageSize - 2 * margin;
    if (methodIdx == 0) {
        // Method 1 keeps two 16-bit keys per pixel and shift, and passes the key count to CUB as int
        const size_t numKeys = (size_t)searchDim * searchDim * cropSize * cropSize;
        size_t freeBytes = 0;
        size_t totalBytes = 0;
        Check(cudaMemGetInfo(&freeBytes, &totalBytes));
        if (numKeys > INT_MAX || numKeys * 2 * sizeof(unsigned short) > freeBytes * 0.9) return nullptr;

        auto method = std::make_shared<MutualInfoSortBasedRegistration>(cropSize, cropSize, streams);
        return [=](const uchar* h_imgA, const uchar* h_imgB) {
            float maxMI;
            int bestX, bestY;
            double timeMs;
            method->uploadImages(h_imgA, h_imgB, imageSize, imageSize, streams[0]);
            method->findBestMatch(searchDim, margin, maxMI, bestX, bestY, timeMs);
            return cv::Point(bestX - margin, bestY - margin);
        };
    }
    if (methodIdx == 1) {
        try {
            return wrapCompute(std::make_shared<MutualInfoHistBasedRegistration>(searchDim, imageSize, imageSize, cropSize, cropSize), margin, streams[0]);
        }
        catch (const std::runtime_error&) {
            return nullptr;
        }
    }
    if (methodIdx == 2) return wrapCompute(std::make_shared<MutualInfoHist2BasedRegistration>(searchDim, imageSize, imageSize, cropSize, cropSize), margin, streams[0]);
    if (methodIdx == 3) return wrapCompute(std::make_shared<CrossMutualInformationFFTRegistration>(searchDim, imageSize, imageSize, cropSize, cropSize, CMIF_BINS), margin, streams[0]);
    if (methodIdx == 4) return wrapCompute(std::make_shared<CorrelationRatioRegistration>(searchDim, imageSize, imageSize, cropSize, cropSize, CR_BINS), margin, streams[0]);
    return wrapCompute(std::make_shared<NormalizedGradientFieldFFTRegistration>(searchDim, imageSize, imageSize, cropSize, cropSize), margin, streams[0]);
}

cv::Mat addNoise(const cv::Mat& img, float sigma, cv::RNG& rng) {
    if (sigma <= 0.0f) return img;
    cv::Mat noise(img.size(), CV_32F);
    cv::Mat dst;
    rng.fill(noise, cv::RNG::NORMAL, 0.0, sigma);
    cv::add(img, noise, dst, cv::noArray(), CV_8U);
    return dst;
}

cv::Mat smooth(const cv::Mat& img, float sigma) {
    if (sigma <= 0.0f) return img;
    cv::Mat dst;
    cv::GaussianBlur(img, dst, cv::Size(), sigma);
    return dst;
}

cv::Mat applyScenario(const cv::Mat& img, const Scenario& scenario, cv::RNG& rng) {
    const float angle = rng.uniform(0.0f, 2.0f * (float)CV_PI);
    const float phase = rng.uniform(0.0f, 2.0f * (float)CV_PI);
    const float omega = 2.0f * (float)CV_PI / (1.5f * img.cols);

    cv::Mat dst(img.size(), CV_8U);
    for (int y = 0; y < img.rows; ++y) {
        for (int x = 0; x < img.cols; ++x) {
            float v = img.at<uchar>(y, x);
            if (scenario.invert) v = 255.0f - v;
            if (scenario.nonMonotonic) v = 255.0f * std::fabs(std::fmod(v / 60.0f, 2.0f) - 1.0f);
            const float wave = 0.5f + 0.5f * std::cos(omega * (x * std::cos(angle) + y * std::sin(angle)) + phase);
            dst.at<uchar>(y, x) = cv::saturate_cast<uchar>(v * (scenario.minGain + (1.0f - scenario.minGain) * wave));
        }
    }
    return dst;
}

void runAccuracy(const cv::Mat& matT1, const cv::Mat& matPD, int patchSize, int searchDim, int numTrials, const std::vector<cudaStream_t>& streams) {
    // Align the pair at full resolution, then downsample both
    const int alignedW = (matT1.cols - PAIR_OFFSET_X) / DOWNSAMPLE * DOWNSAMPLE;
    const int alignedH = (matT1.rows - PAIR_OFFSET_Y) / DOWNSAMPLE * DOWNSAMPLE;
    const cv::Size smallSize(alignedW / DOWNSAMPLE, alignedH / DOWNSAMPLE);
    cv::Mat imgT1, imgPD;
    cv::resize(matT1(cv::Rect(0, 0, alignedW, alignedH)), imgT1, smallSize, 0, 0, cv::INTER_AREA);
    cv::resize(matPD(cv::Rect(PAIR_OFFSET_X, PAIR_OFFSET_Y, alignedW, alignedH)), imgPD, smallSize, 0, 0, cv::INTER_AREA);

    std::vector<RegistrationFn> methods;
    for (int m = 0; m < NUM_METHODS; ++m) methods.push_back(createMethod(m, patchSize, searchDim, streams));
    PinnedImage imgA(patchSize * patchSize), imgB(patchSize * patchSize);

    const int margin = searchDim / 2;
    printf("\n### Accuracy: %dx%d patches, search %dx%d, %d trials per row\n\n", patchSize, patchSize, searchDim, searchDim, numTrials);
    printf("Cell: exact shift %% / within 1 px %% / mean error in px\n\n| %-34s |", "Scenario");
    for (const char* name : METHOD_NAMES) printf(" %-18s |", name);
    printf("\n|%s|", std::string(36, '-').c_str());
    for (int m = 0; m < NUM_METHODS; ++m) printf("%s|", std::string(20, '-').c_str());
    printf("\n");

    for (const Scenario& scenario : SCENARIOS) {
        cv::RNG rng(12345);
        std::vector<int> numExact(NUM_METHODS, 0), numClose(NUM_METHODS, 0);
        std::vector<double> sumError(NUM_METHODS, 0.0);

        for (int trial = 0; trial < numTrials; ++trial) {
            // Random patch with at least half of its pixels inside the head
            cv::Rect rectA(0, 0, patchSize, patchSize);
            do {
                rectA.x = rng.uniform(margin, smallSize.width - patchSize - margin + 1);
                rectA.y = rng.uniform(margin, smallSize.height - patchSize - margin + 1);
            } while (cv::countNonZero(imgT1(rectA) > 15) < patchSize * patchSize / 2);

            // B(u + shift) = A(u), so the patch of B starts at rectA - shift
            const cv::Point shift(rng.uniform(-margin, margin + 1), rng.uniform(-margin, margin + 1));
            const cv::Mat patchB = applyScenario((scenario.realPair ? imgPD : imgT1)(rectA - shift), scenario, rng);
            imgA.set(smooth(addNoise(imgT1(rectA), scenario.noiseSigma, rng), scenario.blurSigma));
            imgB.set(smooth(addNoise(patchB, scenario.noiseSigma, rng), scenario.blurSigma));

            for (int m = 0; m < NUM_METHODS; ++m) {
                const cv::Point diff = methods[m](imgA.h_data, imgB.h_data) - shift;
                numExact[m] += diff == cv::Point(0, 0);
                numClose[m] += std::abs(diff.x) <= 1 && std::abs(diff.y) <= 1;
                sumError[m] += std::hypot(diff.x, diff.y);
            }
        }

        printf("| %-34s |", scenario.name);
        for (int m = 0; m < NUM_METHODS; ++m) printf(" %5.1f/%5.1f/%5.2f  |", 100.0 * numExact[m] / numTrials, 100.0 * numClose[m] / numTrials, sumError[m] / numTrials);
        printf("\n");
        fflush(stdout);
    }
}

// Median of repeated runs after a warm-up; stops after maxRuns runs or about 0.5 s
double measureMedianMs(const RegistrationFn& run, const uchar* h_imgA, const uchar* h_imgB) {
    const int numWarmUp = 3;
    const int minRuns = 10;
    const int maxRuns = 200;
    for (int i = 0; i < numWarmUp; ++i) run(h_imgA, h_imgB);

    std::vector<double> times;
    double total = 0.0;
    while ((int)times.size() < minRuns || ((int)times.size() < maxRuns && total < 500.0)) {
        auto start = std::chrono::high_resolution_clock::now();
        run(h_imgA, h_imgB);
        auto end = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        total += times.back();
    }
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2];
}

void runThroughput(const cv::Mat& matT1, const cv::Mat& matPD, const std::vector<cudaStream_t>& streams) {
    printf("\n### Throughput: T1/PD pair, median ms per pair (pairs per second)\n\n| %-5s | %-6s |", "Size", "Search");
    for (const char* name : METHOD_NAMES) printf(" %-17s |", name);
    printf(" CR vs best MI | NGF vs best MI |\n|-------|--------|");
    for (int m = 0; m < NUM_METHODS; ++m) printf("%s|", std::string(19, '-').c_str());
    printf("---------------|----------------|\n");

    for (int imageSize : {128, 256, 512, 1024, 2048}) {
        cv::Mat imgT1, imgPD;
        cv::resize(matT1, imgT1, cv::Size(imageSize, imageSize), 0, 0, cv::INTER_AREA);
        cv::resize(matPD, imgPD, cv::Size(imageSize, imageSize), 0, 0, cv::INTER_AREA);
        PinnedImage imgA((size_t)imageSize * imageSize), imgB((size_t)imageSize * imageSize);
        imgA.set(imgT1);
        imgB.set(imgPD);

        for (int searchDim : {15, 25, 51}) {
            printf("| %-5d | %-6d |", imageSize, searchDim);
            double bestMI = 1e9;
            double methodMs[NUM_METHODS] = {};
            for (int m = 0; m < NUM_METHODS; ++m) {
                const RegistrationFn run = createMethod(m, imageSize, searchDim, streams);
                if (!run) {
                    printf(" %-17s |", "n/a");
                    continue;
                }
                const double ms = measureMedianMs(run, imgA.h_data, imgB.h_data);
                methodMs[m] = ms;
                if (m < NUM_MI_METHODS) bestMI = std::min(bestMI, ms);
                printf(" %8.3f (%6.0f) |", ms, 1000.0 / ms);
            }
            printf(" %12.1fx | %13.1fx |\n", bestMI / methodMs[4], bestMI / methodMs[5]);
            fflush(stdout);
        }
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "both";
    if (mode != "both" && mode != "accuracy" && mode != "throughput") {
        std::cerr << "Usage: ./CompareMethods [accuracy|throughput]" << std::endl;
        return -1;
    }

    const cv::Mat matT1 = cv::imread("img1-2048.png", cv::IMREAD_GRAYSCALE);
    const cv::Mat matPD = cv::imread("img2-2048.png", cv::IMREAD_GRAYSCALE);
    if (matT1.empty() || matPD.empty()) {
        std::cerr << "Error: Could not load img1-2048.png / img2-2048.png (run in the repo root)" << std::endl;
        return -1;
    }

    std::vector<cudaStream_t> streams(1);
    Check(cudaStreamCreate(&streams[0]));
    if (mode != "throughput") {
        // searchDim 25 is the largest one Method 2 supports
        runAccuracy(matT1, matPD, 256, 25, 200, streams);
        runAccuracy(matT1, matPD, 128, 25, 200, streams);
    }
    if (mode != "accuracy") {
        runThroughput(matT1, matPD, streams);
    }
    Check(cudaStreamDestroy(streams[0]));
    return 0;
}
