#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <iostream>
#include <vector>

#include "RgaUtils.h"
#include "im2d.h"
#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "postprocess.h"
#include "rga.h"
#include "rknn_api.h"
#include <dirent.h>

#define SERVER_IP "192.168.124.12" // 替换为服务器的 IP 地址
#define PORT 9000                  // 与服务器端相同的端口

// 辅助函数：确保发送完所有数据
bool sendAll(int sock, const char *data, int length)
{
    int totalSent = 0;
    while (totalSent < length)
    {
        int sent = send(sock, data + totalSent, length - totalSent, 0);
        if (sent <= 0)
        {
            return false;
        }
        totalSent += sent;
    }
    return true;
}

class VideoClient
{
private:
    int sock;
    sockaddr_in server_address;

public:
    // 构造函数：初始化socket
    VideoClient() : sock(-1)
    {
    }

    // 初始化TCP连接
    bool initialize()
    {
        // 创建 TCP socket
        sock = socket(AF_INET, SOCK_STREAM, 0);
        if (sock < 0)
        {
            std::cerr << "Error creating socket" << std::endl;
            return false;
        }

        server_address.sin_family = AF_INET;
        server_address.sin_port = htons(PORT);

        // 将字符串IP地址转换为网络地址结构
        if (inet_pton(AF_INET, SERVER_IP, &server_address.sin_addr) <= 0)
        {
            std::cerr << "Invalid address/ Address not supported" << std::endl;
            return false;
        }

        // 连接到服务器
        if (connect(sock, (struct sockaddr *)&server_address, sizeof(server_address)) < 0)
        {
            std::cerr << "Connection Failed" << std::endl;
            return false;
        }

        std::cout << "Connected to server." << std::endl;
        return true;
    }

    // 发送一帧图像到服务器
    bool sendFrame(cv::Mat &frame)
    {
        // 编码图像为 JPEG 格式
        std::vector<uchar> encoded;
        std::vector<int> qualityParams = {cv::IMWRITE_JPEG_QUALITY, 80}; // 可调节压缩质量
        if (!cv::imencode(".jpg", frame, encoded, qualityParams))
        {
            std::cerr << "Failed to encode frame" << std::endl;
            return false;
        }

        // 发送 4 字节的长度信息（网络字节序）
        int data_len = encoded.size();
        int data_len_net = htonl(data_len);
        // printf("sock:%d ,data_len_net:%d ", sock, data_len_net);
        if (!sendAll(sock, reinterpret_cast<char *>(&data_len_net), sizeof(data_len_net)))
        {
            std::cerr << "Failed to send data length" << std::endl;

            return false;
        }

        // 发送 JPEG 数据

        if (!sendAll(sock, reinterpret_cast<const char *>(encoded.data()), data_len))
        {
            std::cerr << "Failed to send image data" << std::endl;
            return false;
        }

        // 为了查看本地采集结果，可选的在客户端显示窗口
        // cv::imshow("Client Capture", frame);
        // if (cv::waitKey(1) == 27)
        // { // 按 Esc 键退出
        //     return false;
        // }

        return true;
    }

    // 关闭连接
    void closeConnection()
    {
        close(sock);
    }
};

static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

double __get_us(struct timeval t) { return (t.tv_sec * 1000000 + t.tv_usec); }

static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz)
{
    /*
     *
     */
    unsigned char *data;
    int ret;

    data = NULL;

    if (NULL == fp)
    {
        return NULL;
    }

    ret = fseek(fp, ofst, SEEK_SET);
    if (ret != 0)
    {
        printf("blob seek failure.\n");
        return NULL;
    }

    data = (unsigned char *)malloc(sz);
    if (data == NULL)
    {
        printf("buffer malloc failure.\n");
        return NULL;
    }
    ret = fread(data, 1, sz, fp);
    return data;
}

static unsigned char *load_model(const char *filename, int *model_size)
{
    /*
     * 加载模型函数，从指定路径加载模型文件，并将其加载到内存中
     */
    FILE *fp;
    unsigned char *data;

    fp = fopen(filename, "rb");
    if (NULL == fp)
    {
        printf("Open file %s failed.\n", filename);
        return NULL;
    }

    fseek(fp, 0, SEEK_END);
    int size = ftell(fp);

    data = load_data(fp, 0, size);

    fclose(fp);

    *model_size = size;
    return data;
}

int detect(rknn_context ctx, cv::Mat &frame)
{
    /*
     * 负责处理每一帧图像并推理
     *   1. 获取输入输出的数量和属性
     *   2. 根据模型的输入格式，确定输入图像的宽高和通道数
     *   3. 将摄像头捕获的图像进行必要的大小调整
     *   4. 将图像数据传递给rknn引擎进行推理，rknn_run，获取推理结果
     */
    int status = 0;
    size_t actual_size = 0;
    int img_width = 0;
    int img_height = 0;
    int img_channel = 0;
    struct timeval start_time, stop_time, stop_time1; // 记录时间戳。用于计算推理时间
    int ret;

    rga_buffer_t src;
    rga_buffer_t dst;
    im_rect src_rect;
    im_rect dst_rect;
    memset(&src_rect, 0, sizeof(src_rect));
    memset(&dst_rect, 0, sizeof(dst_rect));
    memset(&src, 0, sizeof(src));
    memset(&dst, 0, sizeof(dst));

    // The frame is passed directly, no need to read from a file
    // 图像格式转换，输入需要使用RGB格式，opencv使用的是BGR格式
    cv::Mat img;
    cv::cvtColor(frame, img, cv::COLOR_BGR2RGB); // RKNN需要RGB，而opencv是BGR

    img_width = img.cols;
    img_height = img.rows;

    printf("img width = %d, img height = %d\n", img_width, img_height);

    rknn_input_output_num io_num;
    // 获取模型的输入和输出的数量
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)); // io_num.n_input 和 io_num.n_output 分别表示模型的输入和输出数量。
    if (ret < 0)
    {
        printf("rknn_init error ret=%d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // 获取输入输出的属性
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            printf("rknn_init error ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i])); // 输出每个输入张量的详细信息
    }

    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        dump_tensor_attr(&(output_attrs[i]));
    }

    int channel = 3;
    int width = 0;
    int height = 0;
    // 确定输入格式，根据模型的输入格式（NCHW 或 NHWC）来获取输入张量的宽度、高度和通道数。
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {
        printf("model is NCHW input fmt\n");
        channel = input_attrs[0].dims[1];
        height = input_attrs[0].dims[2];
        width = input_attrs[0].dims[3];
    }
    else
    {
        printf("model is NHWC input fmt\n");
        height = input_attrs[0].dims[1];
        width = input_attrs[0].dims[2];
        channel = input_attrs[0].dims[3];
    }

    printf("model input height=%d, width=%d, channel=%d\n", height, width, channel);

    // 设置输入数据格式，索引、数据类型、尺寸、格式
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = width * height * channel;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].pass_through = 0;

    void *resize_buf = nullptr;

    // Resize the input if needed，图像尺寸调整，将调整后的图像数据存储到inputs[0].buf，模型需要输入640*640
    if (img_width != width || img_height != height)
    {
        printf("resize with RGA!\n");
        resize_buf = malloc(height * width * channel);
        memset(resize_buf, 0x00, height * width * channel);

        src = wrapbuffer_virtualaddr((void *)img.data, img_width, img_height, RK_FORMAT_RGB_888);
        dst = wrapbuffer_virtualaddr((void *)resize_buf, width, height, RK_FORMAT_RGB_888);
        ret = imcheck(src, dst, src_rect, dst_rect);
        if (IM_STATUS_NOERROR != ret)
        {
            printf("%d, check error! %s", __LINE__, imStrError((IM_STATUS)ret));
            return -1;
        }
        IM_STATUS STATUS = imresize(src, dst);
        inputs[0].buf = resize_buf;
    }
    else
    {
        inputs[0].buf = (void *)img.data;
    }

    gettimeofday(&start_time, NULL);
    rknn_inputs_set(ctx, io_num.n_input, inputs); // 设置模型输入

    rknn_output outputs[io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        outputs[i].want_float = 0;
    }

    // 执行推理
    ret = rknn_run(ctx, NULL);
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs, NULL); // 获取推理输出
    gettimeofday(&stop_time, NULL);
    printf("once run use %f ms\n", (__get_us(stop_time) - __get_us(start_time)) / 1000);

    // Post-processing 执后处理
    std::vector<float> out_scales;
    std::vector<int32_t> out_zps;
    for (int i = 0; i < io_num.n_output; ++i)
    {
        out_scales.push_back(output_attrs[i].scale);
        out_zps.push_back(output_attrs[i].zp);
    }

    // 提取检测结果
    int8_t *pblob[10];
    for (int i = 0; i < io_num.n_output; ++i)
    {
        pblob[i] = (int8_t *)outputs[i].buf;
    }

    // 后处理与目标检测框
    GetResultRectYolov10 PostProcess;
    std::vector<float> DetectiontRects;

    PostProcess.GetConvDetectionResult(pblob, out_zps, out_scales, DetectiontRects);

    gettimeofday(&stop_time1, NULL); // 计算推理时间
    printf("postprocess run use %f ms\n", (__get_us(stop_time1) - __get_us(stop_time)) / 1000);

    // 绘制检测框
    for (int i = 0; i < DetectiontRects.size(); i += 6)
    {
        int classId = int(DetectiontRects[i + 0]);
        float conf = DetectiontRects[i + 1];
        int xmin = int(DetectiontRects[i + 2] * float(img_width) + 0.5);
        int ymin = int(DetectiontRects[i + 3] * float(img_height) + 0.5);
        int xmax = int(DetectiontRects[i + 4] * float(img_width) + 0.5);
        int ymax = int(DetectiontRects[i + 5] * float(img_height) + 0.5);

        char text1[256];
        sprintf(text1, "%d:%.2f", classId, conf);
        rectangle(frame, cv::Point(xmin, ymin), cv::Point(xmax, ymax), cv::Scalar(255, 0, 0), 2);
        putText(frame, text1, cv::Point(xmin, ymin + 15), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    }

    printf("== obj: %d \n", int(float(DetectiontRects.size()) / 6.0));

    return 0;
}

int main(int argc, char **argv)
{
    char model_path[256] = "/home/orangepi/YOLO/yolov10_rknn_Cpp_video/examples/rknn_yolov10_demo_open/model/RK3588/yolov10n_i8.rknn";
    // char model_path[256] = "/home/orangepi/YOLO/yolov10_rknn_Cpp_video/examples/rknn_yolov10_demo_open/model/RK3588/yolov10n_fp.rknn";
    // char model_path[256] = "/home/orangepi/YOLO/yolov10_rknn_Cpp_video/examples/rknn_yolov10_demo_open/model/RK3588/yolov10n_zq.rknn";
    int model_data_size = 0; // 存储模型数据的大小

    unsigned char *model_data = load_model(model_path, &model_data_size); // 加载模型文件的路径，
    // printf("Model loaded successfully, size: %d bytes\n", model_data_size);

    rknn_context ctx;                                                // RKNN引擎的上下文对象，后续推理操作通过该对象进行
    int ret = rknn_init(&ctx, model_data, model_data_size, 0, NULL); // 初始化RKNN引擎
    printf("111\n");

    if (ret < 0)
    {
        printf("rknn_init error ret=%d\n", ret);
        return -1;
    }

    // 创建TCP传输对象
    VideoClient client;

    // 初始化连接
    if (!client.initialize())
    {
        return -1;
    }

    // Initialize camera
    cv::VideoCapture cap(0); // 0 is the default camera ID
    if (!cap.isOpened())
    {
        std::cerr << "Error: Could not open camera!" << std::endl;
        return -1;
    }

    int img_width, img_height, channel = 3;
    while (true)
    {
        cv::Mat frame;
        cap >> frame; // Capture frame

        if (frame.empty())
        {
            std::cerr << "Error: Empty frame!" << std::endl;
            break;
        }

        img_width = frame.cols;
        img_height = frame.rows;

        // Perform detection
        detect(ctx, frame);

        // 发送捕获的帧到服务器
        if (!client.sendFrame(frame))
        {
            break;
        }

        // Display the result
        cv::imshow("Detection", frame);

        // Exit on pressing ESC key
        if (cv::waitKey(1) == 27)
        {
            break;
        }
    }

    cap.release();           // Release the camera
    cv::destroyAllWindows(); // Close all OpenCV windows

    // 关闭连接
    client.closeConnection();
    return 0;

    rknn_destroy(ctx); // Release the rknn context
    free(model_data);  // Free the model data
    return 0;
}
