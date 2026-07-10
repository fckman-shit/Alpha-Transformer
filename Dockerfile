# 1. 使用官方推荐的 CUDA 基础镜像 (确保 4060 能跑 GPU)
FROM docker.m.daocloud.io/nvidia/cuda:12.1.0-base-ubuntu22.04

# 2. 设置容器内的工作目录
WORKDIR /app

# 3. 安装 Python 3.12 和 pip
RUN apt-get update && apt-get install -y python3 python3-pip

# 4. 拷贝当前目录的所有内容到容器里的 /app 
# (假设 Dockerfile 放在项目根目录)
COPY . /app

# 5. 安装量化推理必备依赖 (新增了 baostock)
RUN pip3 install --no-cache-dir pandas numpy tqdm TA-Lib torch scikit-learn joblib baostock -i https://pypi.tuna.tsinghua.edu.cn/simple

# 6. 给 shell 脚本权限 (如果没有 init.sh 和 train.sh 可以删掉，只留 test.sh)
RUN chmod +x /app/test.sh

# 7. 设置 Python 路径，防止找不到模块
ENV PYTHONPATH="/app/code/src"

# 默认进入 bash
CMD ["/bin/bash"]