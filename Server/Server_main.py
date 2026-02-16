import argparse
import logging
import socket
import struct
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class ImageServer:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9000,
        max_frame_size: int = 10 * 1024 * 1024,
        socket_timeout_s: float = 5.0,
        reconnect_delay_s: float = 1.0,
        headless: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.max_frame_size = max_frame_size
        self.socket_timeout_s = socket_timeout_s
        self.reconnect_delay_s = reconnect_delay_s
        self.headless = headless

        self.server_socket: Optional[socket.socket] = None
        self.client_socket: Optional[socket.socket] = None

        self.frames_received = 0
        self.bytes_received = 0
        self._last_stat_ts = time.time()
        self._last_frame_count = 0

    @staticmethod
    def read_bytes(sock: socket.socket, bytes_to_read: int) -> Optional[bytes]:
        buffer = bytearray()
        while len(buffer) < bytes_to_read:
            try:
                chunk = sock.recv(bytes_to_read - len(buffer))
            except socket.timeout:
                return None
            if not chunk:
                return None
            buffer.extend(chunk)
        return bytes(buffer)

    def start_server(self) -> None:
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.settimeout(self.socket_timeout_s)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(8)
        logging.info("Server listening on %s:%d", self.host, self.port)

    def accept_client(self) -> Optional[Tuple[str, int]]:
        if self.server_socket is None:
            raise RuntimeError("Server is not started")

        try:
            self.client_socket, address = self.server_socket.accept()
            self.client_socket.settimeout(self.socket_timeout_s)
            logging.info("Client connected from %s:%d", address[0], address[1])
            return address
        except socket.timeout:
            return None

    def _log_runtime_stats(self) -> None:
        now = time.time()
        elapsed = now - self._last_stat_ts
        if elapsed < 1.0:
            return

        frame_delta = self.frames_received - self._last_frame_count
        fps = frame_delta / elapsed
        mbps = (self.bytes_received * 8.0 / max(1.0, now - self._last_stat_ts)) / 1_000_000
        logging.info(
            "stats: total_frames=%d, instant_fps=%.2f, rx_mbps=%.2f",
            self.frames_received,
            fps,
            mbps,
        )
        self.bytes_received = 0
        self._last_stat_ts = now
        self._last_frame_count = self.frames_received

    def handle_images(self) -> None:
        if self.client_socket is None:
            raise RuntimeError("Client is not connected")

        while True:
            data_len_net = self.read_bytes(self.client_socket, 4)
            if data_len_net is None:
                logging.warning("Failed to read frame length or connection timed out/closed")
                break

            data_len = struct.unpack("!I", data_len_net)[0]
            if data_len <= 0 or data_len > self.max_frame_size:
                logging.warning(
                    "Invalid frame length: %d (max=%d), drop connection", data_len, self.max_frame_size
                )
                break

            buf = self.read_bytes(self.client_socket, data_len)
            if buf is None:
                logging.warning("Failed to read image payload")
                break

            self.frames_received += 1
            self.bytes_received += data_len

            frame = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                logging.warning("Failed to decode frame")
                continue

            if not self.headless:
                cv2.imshow("Server Received", frame)
                if cv2.waitKey(1) == 27:
                    logging.info("ESC pressed, stopping server")
                    break

            self._log_runtime_stats()

    def close_client(self) -> None:
        if self.client_socket is not None:
            try:
                self.client_socket.close()
            finally:
                self.client_socket = None

    def stop_server(self) -> None:
        self.close_client()
        if self.server_socket is not None:
            try:
                self.server_socket.close()
            finally:
                self.server_socket = None
        cv2.destroyAllWindows()

    def serve_forever(self) -> None:
        self.start_server()
        try:
            while True:
                address = self.accept_client()
                if address is None:
                    continue

                try:
                    self.handle_images()
                except Exception as exc:  # noqa: BLE001
                    logging.exception("Unexpected error while handling client: %s", exc)
                finally:
                    self.close_client()
                    logging.info("Client disconnected, wait %.1fs and continue", self.reconnect_delay_s)
                    time.sleep(self.reconnect_delay_s)
        finally:
            self.stop_server()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TCP image server for RKNN stream")
    parser.add_argument("--host", default="0.0.0.0", help="bind host, default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=9000, help="bind port, default: 9000")
    parser.add_argument(
        "--max-frame-size",
        type=int,
        default=10 * 1024 * 1024,
        help="max JPEG payload size in bytes, default: 10MB",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="socket timeout seconds")
    parser.add_argument("--reconnect-delay", type=float, default=1.0, help="seconds before accepting next client")
    parser.add_argument("--headless", action="store_true", help="disable imshow for no-GUI environments")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    server = ImageServer(
        host=args.host,
        port=args.port,
        max_frame_size=args.max_frame_size,
        socket_timeout_s=args.timeout,
        reconnect_delay_s=args.reconnect_delay,
        headless=args.headless,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Server interrupted by user")
    finally:
        server.stop_server()
