# 代码分析（RKNN_YOLOv11_TCP）

## 当前仓库结构
- `README.md`：总体说明项目用途（香橙派推理 + TCP 传图到 PC 显示）。
- `Server/Server_main.py`：服务端接收 JPEG 帧并显示。

## 服务端实现逻辑（`Server_main.py`）
1. 初始化：
   - 默认监听 `0.0.0.0:9000`。
   - 维护 `server_socket` 和 `client_socket`。
2. `start_server()`：
   - 创建 TCP socket。
   - 打开 `SO_REUSEADDR` 便于重启复用端口。
   - `listen(3)` 后阻塞在 `accept()` 等待客户端。
3. `handle_images()`：
   - 先读 4 字节大端无符号整数（`!I`）作为 JPEG 长度。
   - 按长度继续读取完整 JPEG 二进制。
   - `cv2.imdecode` 解码后 `cv2.imshow` 实时展示。
   - ESC 退出循环。
4. `read_bytes()`：
   - 循环 `recv`，确保拿到精确字节数（解决 TCP 粘包/拆包）。
5. 退出清理：
   - 关闭 client/server socket。
   - `cv2.destroyAllWindows()` 释放窗口资源。

## 优点
- 协议简单明确：`4字节长度 + JPEG payload`，实现成本低。
- `read_bytes()` 设计正确，避免“按次 recv 恰好读完”的错误假设。
- 出错路径有基本日志，便于初步定位问题。

## 主要风险与改进建议
1. 仅支持单客户端：
   - 现在 `accept()` 一次后只服务一个连接。
   - 若需要多设备并发，可加线程/`asyncio`/进程池。
2. 缺少超时与异常恢复：
   - 建议设置 `socket.settimeout`，避免网络异常时长期阻塞。
   - `handle_images()` 中可细化异常捕获，自动断开重连。
3. 缺少完整性与安全限制：
   - 建议限制单帧最大长度（如 5~10MB），防止异常长度导致内存压力。
   - 可加入简单帧头校验（magic/version）提升协议健壮性。
4. 帧率与吞吐不可观测：
   - 建议打印/上报 FPS、平均延迟、接收带宽等指标。
5. GUI 依赖：
   - `cv2.imshow` 需图形环境。在无桌面服务器运行会失败。
   - 可增加 `--headless` 模式（仅接收并保存/转发）。
6. 编解码链路损耗：
   - JPEG 压缩会有画质损失；若更关注检测框细节可调高质量参数，或改用更高效编码方案。

## 建议的最小演进路线
- 第一步：增加 `max_frame_size`、socket 超时、异常信息与连接重试。
- 第二步：加入可选无界面模式 + FPS/时延统计。
- 第三步：支持多客户端（线程模型即可）。
- 第四步：协议版本化（magic + version + length + payload）。
