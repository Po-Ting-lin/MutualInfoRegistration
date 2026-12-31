// Computes the CR and NGF score maps of one image pair and adds them, to study a combined registration score.
// Writes every map as a heat map (.png) and as raw numbers (.csv), and all of them side by side (all.png).
// Usage: ./build/FuseScoreMaps [imgA] [imgB] [search_rad] [cr_bins] [output_dir]   (run in the repo root)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "CorrelationRatioRegistration.h"
#include "NormalizedGradientFieldFFTRegistration.h"

struct ScoreMap {
    std::string name;  // file name
    std::string title; // ASCII, drawn above the heat map
    cv::Mat scores;    // CV_32F, searchDim x searchDim; row = dy + searchRad, column = dx + searchRad
};

struct Peak {
    cv::Point shift;
    float score;
};

Peak findBest(const cv::Mat& scores) {
    double maxScore;
    cv::Point best;
    cv::minMaxLoc(scores, nullptr, &maxScore, nullptr, &best);
    return {best - cv::Point(scores.cols / 2, scores.rows / 2), (float)maxScore};
}

// Highest local maximum that is not the best one. Border shifts do not count, they may only be the slope of a peak outside.
// Returns false when there is none.
bool findSecondPeak(const cv::Mat& scores, const Peak& best, Peak& second) {
    const cv::Point center(scores.cols / 2, scores.rows / 2);
    bool found = false;
    for (int y = 1; y < scores.rows - 1; ++y) {
        for (int x = 1; x < scores.cols - 1; ++x) {
            const float score = scores.at<float>(y, x);
            const cv::Point shift = cv::Point(x, y) - center;
            double neighbourMax;
            cv::minMaxLoc(scores(cv::Rect(x - 1, y - 1, 3, 3)), nullptr, &neighbourMax);
            if (shift == best.shift || score < neighbourMax || (found && score <= second.score)) continue;
            second = {shift, score};
            found = true;
        }
    }
    return found;
}

cv::Mat scaleToUnitRange(const cv::Mat& scores) {
    cv::Mat dst;
    cv::normalize(scores, dst, 0.0, 1.0, cv::NORM_MINMAX);
    return dst;
}

// Light to dark blue, evenly spaced colors (BGR)
cv::Vec3b scoreColor(float t) {
    const cv::Vec3f stops[] = {{253, 227, 204}, {247, 200, 157}, {241, 171, 106}, {237, 140, 51}, {205, 112, 35}, {172, 87, 23}, {126, 61, 14}};
    const int numSteps = 6;
    const float position = std::min(std::max(t, 0.0f), 1.0f) * numSteps;
    const int i = std::min((int)position, numSteps - 1);
    return cv::Vec3b(stops[i] + (stops[i + 1] - stops[i]) * (position - i));
}

void drawText(cv::Mat& canvas, const std::string& text, cv::Point origin, double scale, int thickness = 1) {
    cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(40, 40, 40), thickness, cv::LINE_AA);
}

cv::Mat drawHeatMap(const ScoreMap& map) {
    const int searchDim = map.scores.cols;
    const int searchRad = searchDim / 2;
    const int cell = std::max(4, 574 / searchDim);
    const int plotSize = cell * searchDim;
    const cv::Point plot(70, 80);
    cv::Mat canvas(plot.y + plotSize + 60, plot.x + plotSize + 130, CV_8UC3, cv::Scalar(255, 255, 255));

    double minScore, maxScore;
    cv::minMaxLoc(map.scores, &minScore, &maxScore);
    const float invRange = maxScore > minScore ? (float)(1.0 / (maxScore - minScore)) : 0.0f;
    for (int y = 0; y < searchDim; ++y) {
        for (int x = 0; x < searchDim; ++x) {
            const cv::Vec3b color = scoreColor((map.scores.at<float>(y, x) - (float)minScore) * invRange);
            cv::rectangle(canvas, cv::Rect(plot.x + x * cell, plot.y + y * cell, cell, cell), cv::Scalar(color), cv::FILLED);
        }
    }

    // Best shift
    const Peak best = findBest(map.scores);
    const cv::Rect bestCell(plot.x + (best.shift.x + searchRad) * cell, plot.y + (best.shift.y + searchRad) * cell, cell, cell);
    cv::rectangle(canvas, bestCell + cv::Size(8, 8) - cv::Point(4, 4), cv::Scalar(255, 255, 255), 5, cv::LINE_AA);
    cv::rectangle(canvas, bestCell + cv::Size(8, 8) - cv::Point(4, 4), cv::Scalar(20, 90, 235), 2, cv::LINE_AA);
    drawText(canvas, map.title, cv::Point(plot.x, 32), 0.75, 2);
    drawText(canvas, cv::format("best: dx %+d, dy %+d   score %.4g", best.shift.x, best.shift.y, best.score), cv::Point(plot.x, 62), 0.55);

    // Axes
    for (int i = 0; i <= 4; ++i) {
        const int shift = -searchRad + i * searchRad / 2;
        const int offset = (shift + searchRad) * cell + cell / 2;
        const std::string label = cv::format("%+d", shift);
        cv::line(canvas, plot + cv::Point(offset, plotSize), plot + cv::Point(offset, plotSize + 5), cv::Scalar(120, 120, 120));
        cv::line(canvas, plot + cv::Point(-5, offset), plot + cv::Point(0, offset), cv::Scalar(120, 120, 120));
        drawText(canvas, label, plot + cv::Point(offset - 14, plotSize + 22), 0.45);
        drawText(canvas, label, plot + cv::Point(-42, offset + 5), 0.45);
    }
    drawText(canvas, "dx (px)", plot + cv::Point(plotSize / 2 - 28, plotSize + 46), 0.5);
    drawText(canvas, "dy", plot + cv::Point(-62, plotSize / 4), 0.5);

    // Color scale
    const cv::Point bar = plot + cv::Point(plotSize + 24, 0);
    for (int y = 0; y < plotSize; ++y) {
        const cv::Vec3b color = scoreColor(1.0f - (float)y / (plotSize - 1));
        cv::line(canvas, bar + cv::Point(0, y), bar + cv::Point(16, y), cv::Scalar(color));
    }
    for (int i = 0; i <= 4; ++i) {
        drawText(canvas, cv::format("%.4g", maxScore + (minScore - maxScore) * i / 4), bar + cv::Point(22, 10 + i * (plotSize - 10) / 4), 0.45);
    }
    return canvas;
}

bool writeCsv(const std::string& path, const cv::Mat& scores) {
    const int searchRad = scores.cols / 2;
    std::ofstream file(path);
    file << "dy\\dx";
    for (int x = 0; x < scores.cols; ++x) file << "," << x - searchRad;
    file << "\n";
    for (int y = 0; y < scores.rows; ++y) {
        file << y - searchRad;
        for (int x = 0; x < scores.cols; ++x) file << "," << cv::format("%.9g", scores.at<float>(y, x));
        file << "\n";
    }
    return file.good();
}

int main(int argc, char** argv) {
    const std::string pathA = argc > 1 ? argv[1] : "test_img_mod1_1024.png";
    const std::string pathB = argc > 2 ? argv[2] : "test_img_mod2_1024.png";
    const int searchRad = argc > 3 ? std::atoi(argv[3]) : 20;
    const int crBins = argc > 4 ? std::atoi(argv[4]) : 32;
    const std::string outputDir = argc > 5 ? argv[5] : "build/score_maps";

    const cv::Mat imgA = cv::imread(pathA, cv::IMREAD_GRAYSCALE);
    const cv::Mat imgB = cv::imread(pathB, cv::IMREAD_GRAYSCALE);
    if (imgA.empty() || imgB.empty() || imgA.size() != imgB.size()) {
        std::cerr << "Error: Could not load " << pathA << " and " << pathB << " with the same size (run in the repo root)" << std::endl;
        return -1;
    }
    const int searchDim = 2 * searchRad + 1;
    const int cropW = imgA.cols - 2 * searchRad;
    const int cropH = imgA.rows - 2 * searchRad;
    if (searchRad < 1 || cropW < 3 || cropH < 3 || crBins < 2 || crBins > 256) {
        std::cerr << "Usage: ./FuseScoreMaps [imgA] [imgB] [search_rad] [cr_bins 2-256] [output_dir]" << std::endl;
        return -1;
    }

    // Both methods get the same images and the same central template
    const size_t imgSize = (size_t)imgA.cols * imgA.rows * sizeof(uchar);
    uchar* h_imgA = nullptr;
    uchar* h_imgB = nullptr;
    Check(cudaMallocHost(&h_imgA, imgSize));
    Check(cudaMallocHost(&h_imgB, imgSize));
    for (int y = 0; y < imgA.rows; ++y) {
        std::copy_n(imgA.ptr(y), imgA.cols, h_imgA + (size_t)y * imgA.cols);
        std::copy_n(imgB.ptr(y), imgB.cols, h_imgB + (size_t)y * imgB.cols);
    }

    cudaStream_t stream;
    Check(cudaStreamCreate(&stream));
    std::vector<ScoreMap> maps;
    {
        CorrelationRatioRegistration cr(searchDim, imgA.cols, imgA.rows, cropW, cropH, crBins);
        NormalizedGradientFieldFFTRegistration ngf(searchDim, imgA.cols, imgA.rows, cropW, cropH);
        cr.compute(h_imgA, h_imgB, searchRad, stream);
        ngf.compute(h_imgA, h_imgB, searchRad, stream);
        maps.push_back({"cr", cv::format("CR, %d bins", crBins), cv::Mat(searchDim, searchDim, CV_32F, (void*)cr.getScoreMap()).clone()});
        maps.push_back({"ngf", "NGF", cv::Mat(searchDim, searchDim, CV_32F, (void*)ngf.getScoreMap()).clone()});
    }
    Check(cudaStreamDestroy(stream));
    Check(cudaFreeHost(h_imgA));
    Check(cudaFreeHost(h_imgB));

    // The two scores have different ranges, so the plain sum follows the one that varies more
    maps.push_back({"sum", "CR + NGF", maps[0].scores + maps[1].scores});
    maps.push_back({"sum_scaled", "CR + NGF, each scaled to 0..1", scaleToUnitRange(maps[0].scores) + scaleToUnitRange(maps[1].scores)});

    std::filesystem::create_directories(outputDir);
    printf("%s -> %s, %dx%d, template %dx%d, search +-%d px\n\n", pathA.c_str(), pathB.c_str(), imgA.cols, imgA.rows, cropW, cropH, searchRad);
    printf("%-11s | %-10s | %-9s | %-21s | %-22s\n", "Map", "Best shift", "Score", "Range (min to max)", "Second peak");
    std::vector<cv::Mat> plots;
    bool success = true;
    for (const ScoreMap& map : maps) {
        double minScore, maxScore;
        cv::minMaxLoc(map.scores, &minScore, &maxScore);
        const Peak best = findBest(map.scores);
        const bool isOnBorder = std::max(std::abs(best.shift.x), std::abs(best.shift.y)) == searchRad;
        Peak second;
        const std::string secondText = findSecondPeak(map.scores, best, second) ? cv::format("(%+d, %+d) %.6g", second.shift.x, second.shift.y, second.score) : "none";
        printf("%-11s | (%+d, %+d)%*s | %-9.6g | %-9.6g - %-9.6g | %s%s\n", map.name.c_str(), best.shift.x, best.shift.y, std::max(0, 2 - (std::abs(best.shift.x) > 9) - (std::abs(best.shift.y) > 9)), "", best.score, minScore, maxScore, secondText.c_str(), isOnBorder ? "   WARNING: best shift is on the search border" : "");

        plots.push_back(drawHeatMap(map));
        success &= cv::imwrite(outputDir + "/" + map.name + ".png", plots.back());
        success &= writeCsv(outputDir + "/" + map.name + ".csv", map.scores);
    }

    cv::Mat top, bottom, all;
    cv::hconcat(plots[0], plots[1], top);
    cv::hconcat(plots[2], plots[3], bottom);
    cv::vconcat(top, bottom, all);
    success &= cv::imwrite(outputDir + "/all.png", all);
    if (!success) {
        std::cerr << "Error: Could not write to " << outputDir << std::endl;
        return -1;
    }
    printf("\nHeat maps (.png) and raw scores (.csv) are in %s\n", outputDir.c_str());
    return 0;
}
