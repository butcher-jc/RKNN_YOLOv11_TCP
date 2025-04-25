import socket
import struct
import cv2
import numpy as np

class ImageServer:
    def __init__(self, host='0.0.0.0', port=9000):
        self.host = host
        self.port = port
        self.server_socket = None
        self.client_socket = None

    # 辅助函数：确保读取指定字节数
    def read_bytes(self, sock, bytes_to_read):
        buffer = b""
        while len(buffer) < bytes_to_read:
            chunk = sock.recv(bytes_to_read - len(buffer))
            if not chunk:
                return None
            buffer += chunk
        return buffer

    # 启动服务器并等待客户端连接
    def start_server(self):
        # 创建 socket
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        # 绑定地址
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(3)
        print(f"Server listening on {self.host}:{self.port} ...")

        # 等待客户端连接
        self.client_socket, address = self.server_socket.accept()
        print(f"Client connected from {address}.")

    # 处理图像数据
    def handle_images(self):
        while True:
            # 先接收一个 4 字节的整数（网络字节序），表示后续 JPEG 数据的长度
            data_len_net = self.read_bytes(self.client_socket, 4)
            if data_len_net is None:
                print("Failed to read data length")
                break

            data_len = struct.unpack('!I', data_len_net)[0]
            if data_len <= 0:
                print(f"Invalid data length: {data_len}")
                break

            # 接收 JPEG 数据
            buf = self.read_bytes(self.client_socket, data_len)
            if buf is None:
                print("Failed to read image data")
                break

            # 解码 JPEG 数据为图像
            frame = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                print("Failed to decode frame")
                continue

            # 显示图像
            cv2.imshow("Server Received", frame)
            if cv2.waitKey(1) == 27:  # 按 Esc 键退出
                break

    # 关闭服务器
    def stop_server(self):
        if self.client_socket:
            self.client_socket.close()
        if self.server_socket:
            self.server_socket.close()
        cv2.destroyAllWindows()

# 主程序
if __name__ == "__main__":
    server = ImageServer(host='0.0.0.0', port=9000)
    try:
        server.start_server()
        server.handle_images()
    except KeyboardInterrupt:
        print("Server interrupted by user.")
    finally:
        server.stop_server()
