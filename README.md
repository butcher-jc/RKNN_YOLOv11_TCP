# RKNN_YOLOv11_TCP

本项目用于在香橙派/瑞芯微平台上进行 YOLO 推理，并将结果帧通过 TCP 发送到 PC 端显示。

## 架构说明

- **Client（板端）**：C++17 + RKNN + OpenCV + RGA
  - 当前编译入口是 `main_camera_async.cc`（多线程采集+推理流水线）。
- **Server（PC端）**：Python + socket + OpenCV
  - 接收协议：`4-byte length (network order)` + `JPEG payload`。

## 目录

- `Client/`：板端推理与推流代码
- `Server/`：服务端接收与显示代码（`Server_main.py`）

## 快速运行

### 1) 运行服务端（PC）

```bash
cd Server
python3 Server_main.py --host 0.0.0.0 --port 9000
```

常用参数：

- `--headless`：无 GUI 环境运行（不使用 `imshow`）
- `--max-frame-size`：最大帧大小（默认 10MB）
- `--timeout`：socket 超时（默认 5s）
- `--reconnect-delay`：客户端断连后等待再继续接收（默认 1s）

例如：

```bash
python3 Server_main.py --port 9000 --headless --timeout 5 --max-frame-size 10485760
```

### 2) 编译运行板端（Client）

请参考：`Client/yolov10_rknn_Cpp_video_TCPsever/README.md`

> 注意：Client 侧的 server IP/端口需与 Server 参数一致。

## 工程建议

- 建议将模型路径、IP、端口、线程数等改为统一配置文件管理。
- 生产环境建议放在可信内网，或通过 TLS/VPN 保护传输链路。
