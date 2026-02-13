#include "rknn_worker.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <opencv2/imgproc.hpp>

namespace
{
double to_ms(const std::chrono::steady_clock::duration& d)
{
    return std::chrono::duration<double, std::milli>(d).count();
}
} // namespace

RknnWorker::RknnWorker(const WorkerConfig& cfg) : cfg_(cfg) {}

RknnWorker::~RknnWorker()
{
    if (ctx_ > 0)
    {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
}

bool RknnWorker::load_model(std::vector<unsigned char>& model_data)
{
    std::ifstream ifs(cfg_.model_path, std::ios::binary);
    if (!ifs.is_open())
    {
        printf("failed to open model: %s\n", cfg_.model_path.c_str());
        return false;
    }
    ifs.seekg(0, std::ios::end);
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    model_data.resize(static_cast<size_t>(size));
    if (!ifs.read(reinterpret_cast<char*>(model_data.data()), size))
    {
        printf("failed to read model\n");
        return false;
    }
    return true;
}

bool RknnWorker::init()
{
    int ret = -1;
    if (cfg_.use_dup_context && cfg_.shared_ctx != nullptr)
    {
        ret = rknn_dup_context(cfg_.shared_ctx, &ctx_);
    }
    else
    {
        std::vector<unsigned char> model_data;
        if (!load_model(model_data))
        {
            return false;
        }
        ret = rknn_init(&ctx_, model_data.data(), model_data.size(), 0, nullptr);
    }

    if (ret < 0)
    {
        printf("rknn init/dup failed: %d\n", ret);
        return false;
    }

    // RKNN 建议在 init 之后调用，按线程绑定到指定 NPU core。
    ret = rknn_set_core_mask(ctx_, cfg_.core_mask);
    if (ret < 0)
    {
        printf("set core mask failed: %d\n", ret);
        return false;
    }

    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0)
    {
        printf("query io num failed: %d\n", ret);
        return false;
    }

    input_attrs_.resize(io_num_.n_input);
    for (int i = 0; i < io_num_.n_input; ++i)
    {
        input_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            return false;
        }
    }

    output_attrs_.resize(io_num_.n_output);
    for (int i = 0; i < io_num_.n_output; ++i)
    {
        output_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            return false;
        }
    }

    if (input_attrs_[0].fmt == RKNN_TENSOR_NCHW)
    {
        model_channel_ = input_attrs_[0].dims[1];
        model_height_ = input_attrs_[0].dims[2];
        model_width_ = input_attrs_[0].dims[3];
    }
    else
    {
        model_height_ = input_attrs_[0].dims[1];
        model_width_ = input_attrs_[0].dims[2];
        model_channel_ = input_attrs_[0].dims[3];
    }

    if (cfg_.input_width > 0)
        model_width_ = cfg_.input_width;
    if (cfg_.input_height > 0)
        model_height_ = cfg_.input_height;

    return true;
}

bool RknnWorker::infer_frame(const FrameItem& item, double& infer_ms, double& e2e_ms)
{
    cv::Mat rgb;
    cv::cvtColor(item.frame, rgb, cv::COLOR_BGR2RGB);

    cv::Mat resized;
    if (rgb.cols != model_width_ || rgb.rows != model_height_)
    {
        // 当前版本下，opencv/rga 都走统一 resize 行为，保证接口兼容。
        if (cfg_.preproc == "rga")
        {
            // TODO: 这里可替换为 RGA resize 路径。
        }
        cv::resize(rgb, resized, cv::Size(model_width_, model_height_));
    }
    else
    {
        resized = rgb;
    }

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = model_width_ * model_height_ * model_channel_;
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    input.buf = resized.data;

    int ret = rknn_inputs_set(ctx_, 1, &input);
    if (ret < 0)
    {
        return false;
    }

    std::vector<rknn_output> outputs(io_num_.n_output);
    for (int i = 0; i < io_num_.n_output; ++i)
    {
        outputs[i].want_float = 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    ret = rknn_run(ctx_, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    if (ret < 0)
    {
        return false;
    }

    ret = rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr);
    if (ret < 0)
    {
        return false;
    }

    std::vector<float> out_scales;
    std::vector<int32_t> out_zps;
    for (int i = 0; i < io_num_.n_output; ++i)
    {
        out_scales.push_back(output_attrs_[i].scale);
        out_zps.push_back(output_attrs_[i].zp);
    }

    int8_t* pblob[10] = {nullptr};
    int blob_num = std::min(static_cast<int>(io_num_.n_output), 10);
    for (int i = 0; i < blob_num; ++i)
    {
        pblob[i] = reinterpret_cast<int8_t*>(outputs[i].buf);
    }

    std::vector<float> dets;
    postprocess_.GetConvDetectionResult(pblob, out_zps, out_scales, dets);

    auto done = std::chrono::steady_clock::now();
    infer_ms = to_ms(t1 - t0);
    e2e_ms = to_ms(done - item.ts_capture);

    rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
    return true;
}
