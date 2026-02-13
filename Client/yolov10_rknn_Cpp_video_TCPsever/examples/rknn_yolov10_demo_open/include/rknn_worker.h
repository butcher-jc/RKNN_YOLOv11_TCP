#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include "postprocess.h"
#include "rknn_api.h"

struct FrameItem
{
    cv::Mat frame;
    uint64_t frame_id = 0;
    std::chrono::steady_clock::time_point ts_capture;
};

struct WorkerConfig
{
    std::string model_path;
    int input_width = 640;
    int input_height = 640;
    bool use_dup_context = false;
    std::string preproc = "opencv";
    rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
    rknn_context* shared_ctx = nullptr;
};

struct WorkerStats
{
    uint64_t processed = 0;
    double infer_sum_ms = 0.0;
    double e2e_sum_ms = 0.0;
    double max_e2e_ms = 0.0;
    std::vector<double> e2e_samples;
};

class RknnWorker
{
public:
    explicit RknnWorker(const WorkerConfig& cfg);
    ~RknnWorker();

    bool init();
    bool infer_frame(const FrameItem& item, double& infer_ms, double& e2e_ms);

private:
    bool load_model(std::vector<unsigned char>& model_data);

private:
    WorkerConfig cfg_;
    rknn_context ctx_ = 0;
    rknn_input_output_num io_num_{};
    std::vector<rknn_tensor_attr> input_attrs_;
    std::vector<rknn_tensor_attr> output_attrs_;
    int model_width_ = 0;
    int model_height_ = 0;
    int model_channel_ = 3;
    GetResultRectYolov10 postprocess_;
};
