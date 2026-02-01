#pragma once
#include <string>
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cudaHelper.h"
#define ROUND(a) (uchar)(a + 0.55f)
#define WARP_SIZE 32

typedef uint64_t uintll;
typedef unsigned char uchar;

inline int iDivUp(int a, int b)
{
    return (a % b != 0) ? (a / b + 1) : (a / b);
}

inline int iAlignUp(int a, int b)
{
    return (a % b != 0) ? (a - a % b + b) : a;
}


static inline std::chrono::system_clock::time_point getTime() {
    return std::chrono::system_clock::now();
}

static inline double getDurationMs(std::chrono::system_clock::time_point t1, std::chrono::system_clock::time_point t2) {
    /* Getting number of milliseconds as an integer. */
    auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
    /* Getting number of milliseconds as a double. */
    std::chrono::duration<double, std::milli> ms_double = t2 - t1;
    return ms_double.count();
}

template<typename T>
static bool isTheSameArr(T* dst1, T* dst2, const int size) {
    double error = 0.0f;
    for (int i = 0; i < size; i++) {
        error += (double)(dst1[i] - dst2[i]);
    }
    printf("error: %f\n", error);
    return error < 1;
}

static void showSomePoints(uintll* arr) {
    for (int i = 0; i < 10; i++) {
        printf("%4" PRIu64 ", ", arr[i]);
    }
    printf("\n");
}

static void showSomePoints(float* arr) {
    for (int i = 0; i < 10; i++) {
        printf("%f, ", arr[i]);
    }
    printf("\n");
}

static void displayImage(const char* name, float* src, int width, int height, float ratio) {
    cv::Mat Out(height, width, CV_32F, src, width * sizeof(float));
    cv::Mat Out2(height, width, CV_8U);
    double minVal;
    double maxVal;
    cv::Point minLoc;
    cv::Point maxLoc;
    minMaxLoc(Out, &minVal, &maxVal, &minLoc, &maxLoc);

    for (int i = 0; i < width * height; i++) {
        Out2.data[i] = 255 * ((src[i] - (float)minVal) / ((float)maxVal - (float)minVal));
    }

    cv::Mat Outmag;
    cv::resize(Out2, Outmag, cv::Size(Out2.cols * ratio, Out2.rows * ratio), ratio, ratio);
    namedWindow(name, cv::WINDOW_AUTOSIZE);
    cv::imshow(name, Outmag);
}
