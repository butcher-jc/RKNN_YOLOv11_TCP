# 仓库介绍

本代码完成了YOLOv11和YOLOv10在香橙派5b上的推理，并将推理后的视频帧通过Socket传输到服务器端，完成显示。

+ Client文件夹：此代码运行在香橙派5b上，具体可参考Client中的README.md
+ Server文件夹：运行在PC端，通过接收香橙派传输的视频帧。

# 注意事项
+ 需要更改Client中的代码，将main.c中的服务器地址修改成自己的服务器IP地址。将Client的端口和Server的端口设置一致，在这里均为9000

```c++
#define SERVER_IP "192.168.124.12" // 替换为服务器的 IP 地址
#define PORT 9000                  // 与服务器端相同的端口
```
