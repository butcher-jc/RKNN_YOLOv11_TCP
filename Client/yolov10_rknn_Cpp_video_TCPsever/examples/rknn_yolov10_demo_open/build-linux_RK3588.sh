
set -e # 该指令用于让脚本在遇到任何错误时立即退出，避免错误被忽略

TARGET_SOC="rk3588" # 设定目标 SoC（System on Chip）为 RK3588
GCC_COMPILER=aarch64-linux-gnu # 指定交叉编译工具链的前缀，表示目标架构是 ARM64（AArch64）。

export LD_LIBRARY_PATH=${TOOL_CHAIN}/lib64:$LD_LIBRARY_PATH # 将交叉编译工具链的 lib64 目录添加到动态链接库搜索路径中，确保编译时能找到必要的库文件。
export CC=${GCC_COMPILER}-gcc
export CXX=${GCC_COMPILER}-g++

# 计算项目根目录3
# dirname $0：获取当前脚本所在目录。
# cd -P "$( dirname "$SOURCE" )"：解析 $SOURCE 变量所在目录（可能用于支持符号链接）。
# pwd：获取当前目录的 绝对路径，存入 ROOT_PWD 变量，表示项目的根目录。
ROOT_PWD=$( cd "$( dirname $0 )" && cd -P "$( dirname "$SOURCE" )" && pwd ) 

# build
BUILD_DIR=${ROOT_PWD}/build/build_linux_aarch64 # BUILD_DIR 变量指定构建目录为 build/build_linux_aarch64，存放所有编译产物。

# 如果目录不存在，则创建。
if [[ ! -d "${BUILD_DIR}" ]]; then
  mkdir -p ${BUILD_DIR}
fi

# 进入构建目录。
# cmake ../..：
#   ../.. 表示 CMakeLists.txt 位于上级目录（通常是 ROOT_PWD）。
#   -DCMAKE_SYSTEM_NAME=Linux 指定目标系统为 Linux。
#   -DTARGET_SOC=${TARGET_SOC} 传递 TARGET_SOC 变量，可能用于 CMake 配置。
cd ${BUILD_DIR}
cmake ../.. -DCMAKE_SYSTEM_NAME=Linux -DTARGET_SOC=${TARGET_SOC}
make -j4
make install
cd -
