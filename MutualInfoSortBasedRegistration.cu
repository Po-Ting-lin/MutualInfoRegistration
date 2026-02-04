#include "MutualInfoSortBasedRegistration.h"
#include <cub/cub.cuh>
#include <vector>
#include <cmath>

// Kernel to map image pairs to joint index
// J = A + B * 256
__global__ void jointIntensityMappingKernel(const uchar* imgA, const uchar* imgB, unsigned short* J, int totalPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalPixels) {
        J[idx] = (unsigned short)imgA[idx] + (unsigned short)imgB[idx] * 256;
    }
}

// Kernel to compute entropy terms: (-p) * log(p)
__global__ void entropyTermKernel(const int* counts, float* terms, const int* numUniquePtr, int totalPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numUnique = *numUniquePtr;
    
    if (idx < numUnique) {
        int count = counts[idx];
        if (count > 0) {
            float p = (float)count / (float)totalPixels;
            terms[idx] = -p * logf(p);
        } else {
            terms[idx] = 0.0f;
        }
    } else {
        terms[idx] = 0.0f;
    }
}

// Kernel to copy reduction result to batch array
__global__ void copyResultKernel(const float* src, float* dst_base, const StepParams* params) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst_base[params->job_idx] = *src;
    }
}

// Kernel to map image pairs to joint index using ROI from full images
__global__ void jointIntensityMappingROIKernel(const uchar* fullImgA, const uchar* fullImgB, unsigned short* J, 
                                               int fullWidth,
                                               const StepParams* params,
                                               int cropW, int cropH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalCropPixels = cropW * cropH;
    
    int xA = params->xA;
    int yA = params->yA;
    int xB = params->xB;
    int yB = params->yB;

    if (idx < totalCropPixels) {
        // Map 1D idx to 2D crop coordinates
        int cY = idx / cropW;
        int cX = idx % cropW;

        // Map crop coordinates to full image coordinates
        int fIdxA = (yA + cY) * fullWidth + (xA + cX);
        int fIdxB = (yB + cY) * fullWidth + (xB + cX);

        J[idx] = (unsigned short)fullImgA[fIdxA] + (unsigned short)fullImgB[fIdxB] * 256;
    }
}

// ... (existing kernels) ...

// =========================================================================================
// MultiStreamMutualInformation Implementation
// =========================================================================================

MutualInfoSortBasedRegistration::MutualInfoSortBasedRegistration(int cropW, int cropH, const std::vector<cudaStream_t>& externalStreams) 
    : cropWidth(cropW), cropHeight(cropH), totalPixels(cropW * cropH) 
{
    streams = externalStreams;
    int numStreams = streams.size();

    d_J.resize(numStreams);
    d_J_aux.resize(numStreams);
    d_unique_keys.resize(numStreams);
    d_counts.resize(numStreams);
    d_num_runs.resize(numStreams);
    d_entropy_terms.resize(numStreams);
    // d_entropy_result.resize(numStreams);
    d_temp_storage.resize(numStreams);
    // h_entropy_result.resize(numStreams);

    // 1. Determine Temp Storage (Do this once using a dummy call or calculation)
    // We can just use the same logic as MutualInformationCUDA constructor
    // Create dummy pointers for sizing
    unsigned short* d_key_dummy = nullptr;
    // unsigned short* d_val_dummy = nullptr; // Unused
    
    // Note: In real code, we should allocate small dummy buffers or pass nullptr if CUB supports it for sizing
    // CUB supports nullptr for sizing.
    size_t temp_bytes_sort = 0;
    size_t temp_bytes_rle = 0;
    size_t temp_bytes_reduce = 0;
    
    cub::DoubleBuffer<unsigned short> dummy_keys(nullptr, nullptr);
    cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes_sort, dummy_keys, totalPixels);
    cub::DeviceRunLengthEncode::Encode(nullptr, temp_bytes_rle, d_key_dummy, d_key_dummy, (int*)nullptr, (int*)nullptr, totalPixels);
    int max_items = (totalPixels < 65536) ? totalPixels : 65536;
    cub::DeviceReduce::Sum(nullptr, temp_bytes_reduce, (float*)nullptr, (float*)nullptr, max_items);

    temp_storage_bytes = temp_bytes_sort;
    if (temp_bytes_rle > temp_storage_bytes) temp_storage_bytes = temp_bytes_rle;
    if (temp_bytes_reduce > temp_storage_bytes) temp_storage_bytes = temp_bytes_reduce;
    
    // 2. Allocate Per-Stream Resources
    for(int i=0; i<numStreams; ++i) {
        // streams[i] is already created externally
        Check(cudaMalloc(&d_J[i], totalPixels * sizeof(unsigned short)));
        Check(cudaMalloc(&d_J_aux[i], totalPixels * sizeof(unsigned short)));
        Check(cudaMalloc(&d_unique_keys[i], totalPixels * sizeof(unsigned short)));
        Check(cudaMalloc(&d_counts[i], totalPixels * sizeof(int)));
        Check(cudaMalloc(&d_num_runs[i], sizeof(int)));
        Check(cudaMalloc(&d_entropy_terms[i], totalPixels * sizeof(float)));
        // Check(cudaMalloc(&d_entropy_result[i], sizeof(float)));
        Check(cudaMalloc(&d_temp_storage[i], temp_storage_bytes));
        // Check(cudaMallocHost(&h_entropy_result[i], sizeof(float)));
    }

    // 3. Pre-allocate Batch Resources
    all_results_capacity = MAX_SEARCH_DIM * MAX_SEARCH_DIM;
    Check(cudaMalloc(&d_all_results, all_results_capacity * sizeof(float)));
    Check(cudaMallocHost(&h_all_results, all_results_capacity * sizeof(float)));

    // 4. Allocate Graph Resources (params, results)
    // int numStreams = streams.size(); // Already declared
    instance_graphs.resize(numStreams, nullptr); // Initialize to nullptr
    d_params.resize(numStreams, nullptr);
    d_reduce_results.resize(numStreams, nullptr);

    // Allocate pinned host memory for ALL steps to avoid race conditions
    // We use a safe upper bound or reallocate if implementation requires
    // Here we use all_results_capacity which corresponds to max Steps
    if (h_params) Check(cudaFreeHost(h_params));
    Check(cudaMallocHost(&h_params, all_results_capacity * sizeof(StepParams)));

    for (int i = 0; i < numStreams; ++i) {
        Check(cudaMalloc(&d_params[i], sizeof(StepParams)));
        Check(cudaMalloc(&d_reduce_results[i], sizeof(float)));
    }
}

void MutualInfoSortBasedRegistration::initGraphs() {
    // Determine block sizes
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;
    int max_possible_items = (totalPixels < 65536) ? totalPixels : 65536;
    int entropyBlocks = (max_possible_items + threadsPerBlock - 1) / threadsPerBlock;

    int numStreams = streams.size();
    for (int i = 0; i < numStreams; ++i) {
        if (instance_graphs[i] != nullptr) {
            Check(cudaGraphExecDestroy(instance_graphs[i]));
            instance_graphs[i] = nullptr;
        }

        // Capture Graph
        cudaGraph_t graph;
        Check(cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeGlobal));

        // 1. Joint Intensity Mapping (uses d_params[i])
        jointIntensityMappingROIKernel<<<blocksPerGrid, threadsPerBlock, 0, streams[i]>>>(
            d_full_imgA, d_full_imgB, d_J[i], 
            fullWidth,
            d_params[i],
            cropWidth, cropHeight
        );

        // 2. Sort
        cub::DoubleBuffer<unsigned short> d_keys(d_J[i], d_J_aux[i]);
        cub::DeviceRadixSort::SortKeys(d_temp_storage[i], temp_storage_bytes, d_keys, totalPixels, 0, sizeof(unsigned short)*8, streams[i]);

        // 3. RLE
        cub::DeviceRunLengthEncode::Encode(
            d_temp_storage[i], temp_storage_bytes, 
            d_keys.Current(), 
            d_unique_keys[i], 
            d_counts[i], 
            d_num_runs[i], 
            totalPixels, 
            streams[i]
        );

        // 4. Entropy Terms
        entropyTermKernel<<<entropyBlocks, threadsPerBlock, 0, streams[i]>>>(
            d_counts[i], d_entropy_terms[i], d_num_runs[i], totalPixels
        );

        // 5. Reduction (to single value in d_reduce_results[i])
        cub::DeviceReduce::Sum(
            d_temp_storage[i], temp_storage_bytes,
            d_entropy_terms[i], d_reduce_results[i],
            max_possible_items, streams[i]
        );

        // 6. Copy Result (from d_reduce_results[i] to d_all_results via copyResultKernel)
        // copyResultKernel needs to know destination index, which is in d_params[i]
        copyResultKernel<<<1, 1, 0, streams[i]>>>(d_reduce_results[i], d_all_results, d_params[i]);

        Check(cudaStreamEndCapture(streams[i], &graph));
        Check(cudaGraphInstantiate(&instance_graphs[i], graph, NULL, NULL, 0));
        Check(cudaGraphDestroy(graph));
    }
    graphsInitialized = true;
}

MutualInfoSortBasedRegistration::~MutualInfoSortBasedRegistration() {
    cleanup();
}

void MutualInfoSortBasedRegistration::cleanup() {
    if (d_full_imgA) Check(cudaFree(d_full_imgA));
    if (d_full_imgB) Check(cudaFree(d_full_imgB));
    d_full_imgA = nullptr;
    d_full_imgB = nullptr;

    for(size_t i=0; i<streams.size(); ++i) {
        if (graphsInitialized) {
            Check(cudaGraphExecDestroy(instance_graphs[i]));
            Check(cudaFree(d_params[i]));
            Check(cudaFree(d_reduce_results[i]));
        }
        
        // Do NOT destroy external streams
        // if(streams[i]) Check(cudaStreamDestroy(streams[i]));
        
        if(d_J[i]) Check(cudaFree(d_J[i]));
        if(d_J_aux[i]) Check(cudaFree(d_J_aux[i]));
        if(d_unique_keys[i]) Check(cudaFree(d_unique_keys[i]));
        if(d_counts[i]) Check(cudaFree(d_counts[i]));
        if(d_num_runs[i]) Check(cudaFree(d_num_runs[i]));
        if(d_entropy_terms[i]) Check(cudaFree(d_entropy_terms[i]));
        // if(d_entropy_result[i]) Check(cudaFree(d_entropy_result[i]));
        if(d_temp_storage[i]) Check(cudaFree(d_temp_storage[i]));
        // if(h_entropy_result[i]) Check(cudaFreeHost(h_entropy_result[i]));
    }
    
    if (d_all_results) Check(cudaFree(d_all_results));
    if (h_all_results) Check(cudaFreeHost(h_all_results));
    
    // Free pinned params
    if (h_params) Check(cudaFreeHost(h_params));
    h_params = nullptr;

    d_all_results = nullptr;
    h_all_results = nullptr;
    all_results_capacity = 0;
    // Clear vectors to prevent double free if cleanup called multiple times (though dtor calls it once)
    streams.clear();
    d_J.clear();
    // ... others ...
}

void MutualInfoSortBasedRegistration::uploadImages(const uchar* fullImgA, const uchar* fullImgB, int width, int height, cudaStream_t stream) {
    if (fullWidth != width || fullHeight != height) {
        if (d_full_imgA) Check(cudaFree(d_full_imgA));
        if (d_full_imgB) Check(cudaFree(d_full_imgB));
        
        fullWidth = width;
        fullHeight = height;
        Check(cudaMalloc(&d_full_imgA, fullWidth * fullHeight * sizeof(uchar)));
        Check(cudaMalloc(&d_full_imgB, fullWidth * fullHeight * sizeof(uchar)));
        graphsInitialized = false; // Need to recapture graphs because pointers changed
    }
    // Use the provided stream (likely stream 0)
    Check(cudaMemcpyAsync(d_full_imgA, fullImgA, fullWidth * fullHeight * sizeof(uchar), cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_full_imgB, fullImgB, fullWidth * fullHeight * sizeof(uchar), cudaMemcpyHostToDevice, stream));
    // Synchronize to ensure upload is complete before search begins if searched on different streams? 
    // Usually main will sync or the streams will serialize if on same stream, 
    // but here we are uploading on stream 0 and searching on streams 0..7. 
    // We need to make sure upload is visible.
    Check(cudaStreamSynchronize(stream)); 
}

void MutualInfoSortBasedRegistration::findBestMatch(int searchDim, int margin, float& maxMI, int& bestX, int& bestY, double& timeMs) {
    maxMI = -1e9;
    bestX = -1;
    bestY = -1;
    
    int totalSteps = searchDim * searchDim;
    
    // Check limit
    if (searchDim > MAX_SEARCH_DIM) {
        printf("Error: searchDim %d exceeds MAX_SEARCH_DIM %d\n", searchDim, MAX_SEARCH_DIM);
        return;
    }
    
    // Start Timing
    Check(cudaDeviceSynchronize());
    auto start = std::chrono::high_resolution_clock::now();

    if (!graphsInitialized) {
        initGraphs();
    }

    // Loop
    int numStreams = streams.size();
    for (int i = 0; i < totalSteps; ++i) {
        int sid = i % numStreams;
        
        int job_idx = i;
        int dy = job_idx / searchDim;
        int dx = job_idx % searchDim; // Relative to search area
        
        int xA = margin;
        int yA = margin;
        int xB = dx;
        int yB = dy;
        
        cudaStream_t s = streams[sid];
        
        // Update Params (Pinned Memory) using unique slot per step
        // to ensure we don't overwrite data before previous async copy consumes it.
        h_params[i].xA = xA;
        h_params[i].yA = yA;
        h_params[i].xB = xB;
        h_params[i].yB = yB;
        h_params[i].job_idx = job_idx;
        
        Check(cudaMemcpyAsync(d_params[sid], &h_params[i], sizeof(StepParams), cudaMemcpyHostToDevice, s));
        
        // Launch Graph
        Check(cudaGraphLaunch(instance_graphs[sid], s));
    }
    
    // Valid synchronization: wait for all relevant streams
    Check(cudaDeviceSynchronize());

    // Copy Results Batch using stream 0
    Check(cudaMemcpyAsync(h_all_results, d_all_results, totalSteps * sizeof(float), cudaMemcpyDeviceToHost, streams[0]));
    Check(cudaStreamSynchronize(streams[0]));

    // Find Best Match on CPU
    for(int i = 0; i < totalSteps; ++i) {
        float mi = -h_all_results[i];
        if (mi > maxMI) {
            maxMI = mi;
            bestX = i % searchDim;
            bestY = i / searchDim;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    timeMs = std::chrono::duration<double, std::milli>(end - start).count();
}
