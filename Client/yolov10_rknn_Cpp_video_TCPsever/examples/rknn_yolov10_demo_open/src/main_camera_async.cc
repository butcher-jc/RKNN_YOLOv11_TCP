#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bounded_queue.h"
#include "rknn_worker.h"

struct AppConfig
{
    std::string model_path;
    std::string camera = "0";
    int threads = 3;
    std::string preproc = "opencv";
    int queue_size = 8;
    DropPolicy drop_policy = DropPolicy::DROP_OLDEST;
    std::vector<int> core_ids = {0, 1, 2};
    bool dup_context = false;
    int width = 640;
    int height = 640;
};

struct RuntimeStats
{
    std::atomic<uint64_t> captured{0};
    std::atomic<uint64_t> processed{0};
    double infer_sum_ms = 0.0;
    double e2e_sum_ms = 0.0;

    std::mutex lat_mtx;
    std::deque<double> e2e_window;
};

static std::atomic<bool> g_stop{false};

void on_sigint(int)
{
    g_stop.store(true);
}

static void usage(const char* app)
{
    std::cout << "Usage:\n"
              << app << " <model.rknn> --camera 0 --threads 3 [--preproc opencv|rga] [--queue 8]"
              << " [--drop oldest|newest] [--core 0,1,2] [--dup_context 0|1] [--width 640 --height 640]\n";
}

static bool parse_core_list(const std::string& s, std::vector<int>& out)
{
    out.clear();
    size_t st = 0;
    while (st < s.size())
    {
        size_t ed = s.find(',', st);
        if (ed == std::string::npos)
            ed = s.size();
        int id = std::stoi(s.substr(st, ed - st));
        if (id < 0 || id > 2)
            return false;
        out.push_back(id);
        st = ed + 1;
    }
    return !out.empty();
}

static rknn_core_mask core_id_to_mask(int id)
{
    if (id == 0)
        return RKNN_NPU_CORE_0;
    if (id == 1)
        return RKNN_NPU_CORE_1;
    return RKNN_NPU_CORE_2;
}

static bool parse_args(int argc, char** argv, AppConfig& cfg)
{
    if (argc < 2)
        return false;

    cfg.model_path = argv[1];
    for (int i = 2; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--camera" && i + 1 < argc)
            cfg.camera = argv[++i];
        else if (arg == "--threads" && i + 1 < argc)
            cfg.threads = std::max(1, atoi(argv[++i]));
        else if (arg == "--preproc" && i + 1 < argc)
            cfg.preproc = argv[++i];
        else if (arg == "--queue" && i + 1 < argc)
            cfg.queue_size = std::max(1, atoi(argv[++i]));
        else if (arg == "--drop" && i + 1 < argc)
        {
            std::string v = argv[++i];
            cfg.drop_policy = (v == "newest") ? DropPolicy::DROP_NEWEST : DropPolicy::DROP_OLDEST;
        }
        else if (arg == "--core" && i + 1 < argc)
        {
            if (!parse_core_list(argv[++i], cfg.core_ids))
                return false;
        }
        else if (arg == "--dup_context" && i + 1 < argc)
            cfg.dup_context = atoi(argv[++i]) != 0;
        else if (arg == "--width" && i + 1 < argc)
            cfg.width = std::max(1, atoi(argv[++i]));
        else if (arg == "--height" && i + 1 < argc)
            cfg.height = std::max(1, atoi(argv[++i]));
        else
            return false;
    }
    return true;
}

int main(int argc, char** argv)
{
    signal(SIGINT, on_sigint);

    AppConfig cfg;
    if (!parse_args(argc, argv, cfg))
    {
        usage(argv[0]);
        return -1;
    }

    BoundedQueue<FrameItem> queue(static_cast<size_t>(cfg.queue_size), cfg.drop_policy);
    RuntimeStats stats;

    cv::VideoCapture cap;
    if (cfg.camera.rfind("rtsp://", 0) == 0)
        cap.open(cfg.camera);
    else
    {
        try
        {
            cap.open(std::stoi(cfg.camera));
        }
        catch (...)
        {
            std::cerr << "invalid --camera value: " << cfg.camera << std::endl;
            return -1;
        }
    }

    if (!cap.isOpened())
    {
        std::cerr << "open camera failed: " << cfg.camera << std::endl;
        return -1;
    }

    rknn_context shared_ctx = 0;
    std::vector<unsigned char> model_data;
    if (cfg.dup_context)
    {
        std::ifstream ifs(cfg.model_path, std::ios::binary);
        ifs.seekg(0, std::ios::end);
        std::streamsize size = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        model_data.resize(static_cast<size_t>(size));
        ifs.read(reinterpret_cast<char*>(model_data.data()), size);
        if (rknn_init(&shared_ctx, model_data.data(), model_data.size(), 0, nullptr) < 0)
        {
            std::cerr << "init shared context failed" << std::endl;
            return -1;
        }
    }

    std::vector<std::thread> infer_threads;
    infer_threads.reserve(cfg.threads);

    for (int i = 0; i < cfg.threads; ++i)
    {
        WorkerConfig wc;
        wc.model_path = cfg.model_path;
        wc.input_width = cfg.width;
        wc.input_height = cfg.height;
        wc.use_dup_context = cfg.dup_context;
        wc.preproc = cfg.preproc;
        wc.shared_ctx = cfg.dup_context ? &shared_ctx : nullptr;
        wc.core_mask = core_id_to_mask(cfg.core_ids[i % cfg.core_ids.size()]);

        infer_threads.emplace_back([wc, &queue, &stats]() {
            RknnWorker worker(wc);
            if (!worker.init())
            {
                g_stop.store(true);
                queue.notify_all();
                return;
            }

            while (!g_stop.load())
            {
                FrameItem item;
                if (!queue.pop(item, g_stop))
                    continue;

                double infer_ms = 0.0;
                double e2e_ms = 0.0;
                if (!worker.infer_frame(item, infer_ms, e2e_ms))
                    continue;

                stats.processed.fetch_add(1);
                {
                    std::lock_guard<std::mutex> lk(stats.lat_mtx);
                    stats.infer_sum_ms += infer_ms;
                    stats.e2e_sum_ms += e2e_ms;
                    stats.e2e_window.push_back(e2e_ms);
                    if (stats.e2e_window.size() > 512)
                        stats.e2e_window.pop_front();
                }
            }
        });
    }

    std::thread capture_thread([&]() {
        uint64_t frame_id = 0;
        while (!g_stop.load())
        {
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            FrameItem item;
            item.frame = frame.clone(); // 跨线程安全
            item.frame_id = frame_id++;
            item.ts_capture = std::chrono::steady_clock::now();
            queue.push(item);
            stats.captured.fetch_add(1);
        }
    });

    auto last_tp = std::chrono::steady_clock::now();
    uint64_t last_cap = 0;
    uint64_t last_proc = 0;

    while (!g_stop.load())
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - last_tp).count();

        uint64_t cap_now = stats.captured.load();
        uint64_t proc_now = stats.processed.load();

        double cap_fps = (cap_now - last_cap) / elapsed;
        double infer_fps = (proc_now - last_proc) / elapsed;
        double avg_infer = 0.0;
        double avg_e2e = 0.0;
        double p95 = 0.0;
        {
            std::lock_guard<std::mutex> lk(stats.lat_mtx);
            avg_infer = proc_now > 0 ? stats.infer_sum_ms / proc_now : 0.0;
            avg_e2e = proc_now > 0 ? stats.e2e_sum_ms / proc_now : 0.0;
            if (!stats.e2e_window.empty())
            {
                std::vector<double> tmp(stats.e2e_window.begin(), stats.e2e_window.end());
                std::sort(tmp.begin(), tmp.end());
                size_t idx = static_cast<size_t>(0.95 * (tmp.size() - 1));
                p95 = tmp[idx];
            }
        }

        std::cout << "[stats] capture_fps=" << cap_fps << " infer_fps=" << infer_fps
                  << " avg_infer_ms=" << avg_infer << " avg_e2e_ms=" << avg_e2e
                  << " p95_e2e_ms=" << p95 << " queue=" << queue.size()
                  << " dropped=" << queue.dropped_count() << std::endl;

        last_tp = now;
        last_cap = cap_now;
        last_proc = proc_now;
    }

    queue.notify_all();
    if (capture_thread.joinable())
        capture_thread.join();
    for (auto& t : infer_threads)
    {
        if (t.joinable())
            t.join();
    }

    cap.release();
    if (shared_ctx > 0)
        rknn_destroy(shared_ctx);

    return 0;
}
