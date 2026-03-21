#include "MutualInfoSortBasedRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <chrono>

// ---------------------------------------------------------------------------
// Kernel 1: batchedJointMappingKernel
// Maps all (searchDim*searchDim) shifts' pixel pairs to 16-bit joint indices
// in one kernel launch.  blockIdx.y selects the shift; blockIdx.x covers pixels.
// Output: d_J_batch[step * totalPixels + pixIdx] = imgA_val + imgB_val * 256
// ---------------------------------------------------------------------------
__global__ void batchedJointMappingKernel(
    const uchar*    fullImgA,
    const uchar*    fullImgB,
    unsigned short* d_J_batch,
    int fullWidth,
    int cropW, int cropH,
    int margin, int searchDim)
{
    int step   = blockIdx.y;
    int pixIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalPixels = cropW * cropH;

    if (pixIdx >= totalPixels || step >= searchDim * searchDim) return;

    int dy = step / searchDim;
    int dx = step % searchDim;

    int cy = pixIdx / cropW;
    int cx = pixIdx % cropW;

    // Template A is always the crop at (margin, margin)
    int fIdxA = (margin + cy) * fullWidth + (margin + cx);
    // Search B shifts by (dx, dy)
    int fIdxB = (dy + cy) * fullWidth + (dx + cx);

    d_J_batch[(size_t)step * totalPixels + pixIdx] =
        (unsigned short)fullImgA[fIdxA] + (unsigned short)fullImgB[fIdxB] * 256;
}

// ---------------------------------------------------------------------------
// Kernel 2: batchedEntropyFromSortedKernel
// One block per sorted segment.  Each of blockDim.x threads scans its own
// consecutive sub-chunk in parallel, then thread 0 merges the 256 boundary
// values (256 iterations, negligible cost).
//
// Per-thread state exported to shared memory:
//   lval/lcount : leftmost partial run (might merge with left neighbour)
//   rval/rcount : rightmost partial run (might merge with right neighbour)
//   local_ent   : entropy contribution from all COMPLETE middle runs
// ---------------------------------------------------------------------------
#define ENTROPY_BLOCK_SIZE 256

__global__ void batchedEntropyFromSortedKernel(
    const unsigned short* d_sorted,
    float*                d_entropy,
    int totalPixels)
{
    __shared__ unsigned short smem_lval[ENTROPY_BLOCK_SIZE];
    __shared__ int            smem_lcount[ENTROPY_BLOCK_SIZE];
    __shared__ unsigned short smem_rval[ENTROPY_BLOCK_SIZE];
    __shared__ int            smem_rcount[ENTROPY_BLOCK_SIZE];
    __shared__ float          smem_lent[ENTROPY_BLOCK_SIZE];

    int seg = blockIdx.x;
    int tid = threadIdx.x;
    int B   = blockDim.x;  // == ENTROPY_BLOCK_SIZE

    const unsigned short* s = d_sorted + (size_t)seg * totalPixels;
    const float inv = 1.0f / (float)totalPixels;

    // Each thread owns a consecutive sub-chunk [start_t, end_t)
    int start_t = (int)((long long)tid       * totalPixels / B);
    int end_t   = (int)((long long)(tid + 1) * totalPixels / B);

    // -----------------------------------------------------------------------
    // Phase 1 (parallel): scan own sub-chunk, collect boundary runs + entropy
    // -----------------------------------------------------------------------
    unsigned short lval = s[start_t];
    int            lcount = 0;          // set when the left partial run ends
    unsigned short rval  = lval;
    int            rcount = 0;
    float          local_ent = 0.0f;

    bool left_finalized = false;
    unsigned short prev  = lval;
    int            count = 1;

    for (int i = start_t + 1; i < end_t; ++i) {
        unsigned short cur = s[i];
        if (cur != prev) {
            if (!left_finalized) {
                lcount = count;
                left_finalized = true;
            } else {
                // [prev, count] is a complete middle run
                float p = (float)count * inv;
                local_ent -= p * __logf(p);
            }
            rval  = cur;
            rcount = 1;
            count  = 1;
            prev   = cur;
        } else {
            ++count;
            rcount = count;
        }
    }
    rval   = prev;
    rcount = count;
    if (!left_finalized) {
        lcount = rcount;   // all-same chunk: lval == rval, lcount == rcount
    }

    smem_lval[tid]   = lval;
    smem_lcount[tid] = lcount;
    smem_rval[tid]   = rval;
    smem_rcount[tid] = rcount;
    smem_lent[tid]   = local_ent;
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 2 (sequential by thread 0): merge B=256 boundary states
    // -----------------------------------------------------------------------
    if (tid != 0) return;

    float total_ent = smem_lent[0];

    // Start with thread 0's left run as the first "open" pending run.
    // It's bounded on the left (segment start), but might merge rightward.
    unsigned short pv = smem_lval[0];
    int            pc = smem_lcount[0];

    // If thread 0 has multiple runs, its left run ends inside it → emit left,
    // then pending becomes thread 0's right run.
    if (smem_lval[0] != smem_rval[0]) {
        float p = (float)pc * inv;
        total_ent -= p * __logf(p);
        pv = smem_rval[0];
        pc = smem_rcount[0];
    }

    for (int t = 1; t < B; ++t) {
        total_ent += smem_lent[t];

        if (smem_lval[t] == pv) {
            // Merge: left boundary of thread t continues the pending run
            pc += smem_lcount[t];

            if (smem_lval[t] != smem_rval[t]) {
                // Pending run now ends inside thread t → emit and move to right run
                float p = (float)pc * inv;
                total_ent -= p * __logf(p);
                pv = smem_rval[t];
                pc = smem_rcount[t];
            }
            // else: all-same thread, pending continues unchanged
        } else {
            // Pending run is complete (bounded on right by thread t's different left value)
            float p = (float)pc * inv;
            total_ent -= p * __logf(p);

            if (smem_lval[t] == smem_rval[t]) {
                // All-same thread t: its one run is the new pending (might merge right)
                pv = smem_lval[t];
                pc = smem_lcount[t];
            } else {
                // Multiple runs: thread t's left run is also complete
                float p2 = (float)smem_lcount[t] * inv;
                total_ent -= p2 * __logf(p2);
                pv = smem_rval[t];
                pc = smem_rcount[t];
            }
        }
    }

    // Final pending = global rightmost run → emit as complete
    float p = (float)pc * inv;
    total_ent -= p * __logf(p);

    d_entropy[seg] = total_ent;
}

// ---------------------------------------------------------------------------
// MutualInfoSortBasedRegistration Implementation
// ---------------------------------------------------------------------------

MutualInfoSortBasedRegistration::MutualInfoSortBasedRegistration(
    int cropW, int cropH, const std::vector<cudaStream_t>& externalStreams)
    : cropWidth(cropW), cropHeight(cropH), totalPixels(cropW * cropH)
{
    // Use the first external stream for all operations
    mainStream = externalStreams.empty() ? 0 : externalStreams[0];
}

void MutualInfoSortBasedRegistration::allocateBatchBuffers(int totalSteps)
{
    // Free previous allocation if size changed
    if (d_J_batch)     { Check(cudaFree(d_J_batch));     d_J_batch     = nullptr; }
    if (d_J_batch_aux) { Check(cudaFree(d_J_batch_aux)); d_J_batch_aux = nullptr; }
    if (d_offsets)     { Check(cudaFree(d_offsets));     d_offsets     = nullptr; }
    if (d_entropy)     { Check(cudaFree(d_entropy));     d_entropy     = nullptr; }
    if (h_entropy)     { Check(cudaFreeHost(h_entropy)); h_entropy     = nullptr; }
    if (d_temp_storage){ Check(cudaFree(d_temp_storage));d_temp_storage= nullptr; }

    size_t totalElems = (size_t)totalSteps * totalPixels;

    Check(cudaMalloc(&d_J_batch,     totalElems * sizeof(unsigned short)));
    Check(cudaMalloc(&d_J_batch_aux, totalElems * sizeof(unsigned short)));
    Check(cudaMalloc(&d_offsets,     (totalSteps + 1) * sizeof(int)));
    Check(cudaMalloc(&d_entropy,     totalSteps * sizeof(float)));
    Check(cudaMallocHost(&h_entropy, totalSteps * sizeof(float)));

    // Build and upload segment offsets [0, N, 2N, ..., totalSteps*N]
    std::vector<int> h_offsets(totalSteps + 1);
    for (int i = 0; i <= totalSteps; ++i)
        h_offsets[i] = i * totalPixels;
    Check(cudaMemcpy(d_offsets, h_offsets.data(), (totalSteps + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // Query CUB temp storage size for segmented radix sort
    cub::DoubleBuffer<unsigned short> dummy(d_J_batch, d_J_batch_aux);
    temp_storage_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortKeys(
        nullptr, temp_storage_bytes,
        dummy, (int)totalElems,
        totalSteps, d_offsets, d_offsets + 1,
        0, 16, mainStream);
    Check(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    allocated_totalSteps = totalSteps;
}

MutualInfoSortBasedRegistration::~MutualInfoSortBasedRegistration()
{
    cleanup();
}

void MutualInfoSortBasedRegistration::cleanup()
{
    if (d_full_imgA)   { Check(cudaFree(d_full_imgA));    d_full_imgA   = nullptr; }
    if (d_full_imgB)   { Check(cudaFree(d_full_imgB));    d_full_imgB   = nullptr; }
    if (d_J_batch)     { Check(cudaFree(d_J_batch));      d_J_batch     = nullptr; }
    if (d_J_batch_aux) { Check(cudaFree(d_J_batch_aux));  d_J_batch_aux = nullptr; }
    if (d_offsets)     { Check(cudaFree(d_offsets));      d_offsets     = nullptr; }
    if (d_entropy)     { Check(cudaFree(d_entropy));      d_entropy     = nullptr; }
    if (h_entropy)     { Check(cudaFreeHost(h_entropy));  h_entropy     = nullptr; }
    if (d_temp_storage){ Check(cudaFree(d_temp_storage)); d_temp_storage= nullptr; }
}

void MutualInfoSortBasedRegistration::uploadImages(
    const uchar* fullImgA, const uchar* fullImgB,
    int width, int height, cudaStream_t stream)
{
    if (fullWidth != width || fullHeight != height) {
        if (d_full_imgA) Check(cudaFree(d_full_imgA));
        if (d_full_imgB) Check(cudaFree(d_full_imgB));
        fullWidth  = width;
        fullHeight = height;
        Check(cudaMalloc(&d_full_imgA, fullWidth * fullHeight * sizeof(uchar)));
        Check(cudaMalloc(&d_full_imgB, fullWidth * fullHeight * sizeof(uchar)));
    }
    Check(cudaMemcpyAsync(d_full_imgA, fullImgA, fullWidth * fullHeight, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_full_imgB, fullImgB, fullWidth * fullHeight, cudaMemcpyHostToDevice, stream));
    Check(cudaStreamSynchronize(stream));
}

void MutualInfoSortBasedRegistration::findBestMatch(
    int searchDim, int margin,
    float& maxMI, int& bestX, int& bestY, double& timeMs)
{
    maxMI = -1e9f;
    bestX = bestY = -1;

    if (searchDim > MAX_SEARCH_DIM) {
        printf("Error: searchDim %d > MAX_SEARCH_DIM %d\n", searchDim, MAX_SEARCH_DIM);
        return;
    }

    int totalSteps = searchDim * searchDim;

    // Lazy (re)allocation if search size changed
    if (totalSteps != allocated_totalSteps) {
        allocateBatchBuffers(totalSteps);
    }

    Check(cudaDeviceSynchronize());
    auto start = std::chrono::high_resolution_clock::now();

    // -----------------------------------------------------------------------
    // Step 1: Build joint index arrays for all shifts in one kernel launch
    // -----------------------------------------------------------------------
    const int BLOCK = 256;
    dim3 mapGrid(iDivUp(totalPixels, BLOCK), totalSteps);
    batchedJointMappingKernel<<<mapGrid, BLOCK, 0, mainStream>>>(
        d_full_imgA, d_full_imgB, d_J_batch,
        fullWidth, cropWidth, cropHeight, margin, searchDim);

    // -----------------------------------------------------------------------
    // Step 2: Sort all segments at once with DeviceSegmentedRadixSort
    // -----------------------------------------------------------------------
    cub::DoubleBuffer<unsigned short> db(d_J_batch, d_J_batch_aux);
    cub::DeviceSegmentedRadixSort::SortKeys(
        d_temp_storage, temp_storage_bytes,
        db, (int)((size_t)totalSteps * totalPixels),
        totalSteps, d_offsets, d_offsets + 1,
        0, 16, mainStream);

    // -----------------------------------------------------------------------
    // Step 3: Compute entropy from sorted segments (one block per segment)
    // -----------------------------------------------------------------------
    batchedEntropyFromSortedKernel<<<totalSteps, ENTROPY_BLOCK_SIZE, 0, mainStream>>>(
        db.Current(), d_entropy, totalPixels);

    // -----------------------------------------------------------------------
    // Step 4: Copy results and find argmax on CPU
    // -----------------------------------------------------------------------
    Check(cudaMemcpyAsync(h_entropy, d_entropy, totalSteps * sizeof(float),
                          cudaMemcpyDeviceToHost, mainStream));
    Check(cudaStreamSynchronize(mainStream));

    auto end = std::chrono::high_resolution_clock::now();
    timeMs = std::chrono::duration<double, std::milli>(end - start).count();

    // Entropy is H(A,B); lower H(A,B) = better alignment, so maximize -H(A,B)
    for (int i = 0; i < totalSteps; ++i) {
        float mi = -h_entropy[i];
        if (mi > maxMI) {
            maxMI = mi;
            bestX = i % searchDim;
            bestY = i / searchDim;
        }
    }
}
