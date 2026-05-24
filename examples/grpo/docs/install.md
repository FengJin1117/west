# GRPO环境安装

``` bash
conda create -n west python=3.10 -y
conda activate west
cd west/examples/grpo

# 需要官方包，换成pypi官方源
pip install git+https://github.com/wenet-e2e/wenet.git

# 预编译，防炸
pip install pyarrow==15.0.2 --prefer-binary

# 按照2.4.0 pytorch，requirements.txt中默认会拉取2.3.0
pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118


# --no-deps避免覆盖已经安装的包。
pip install -r requirements.txt --no-deps

```

```
检查pytorch版本
python -c "import torch; print(torch.__version__)"

# 依赖冲突梳理

- 要：torch >= 2.4（transformers / Qwen Omni 要求）

## 路径二

先按照官方环境，然后在安装grpo环境

```bash
# 基础环境下载
conda create -n grpo python=3.10 -y
conda activate grpo

```

```bash
cd west
# torch不能太低（>= 2.6.0）
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

# 最新版的setuptools废弃了pkg_resources，导致安装flash_attn失败，回退到68.0.0版本
python -m pip install setuptools==68.0.0
# python -c "import pkg_resources; print('OK')"

# 直接安装预编译好的flash-attn文件，避免编译失败
# cuda 11, torch 2.6, python 3.10的版本
pip install flash_attn-2.7.1.post4+cu11torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

pip install -r requirements.txt --no-build-isolation

pip install -r requirements_grpo.txt  --no-build-isolation

pip install numpy==1.26.4
```
# 训练后推理

vllm 0.4.2 requires torch==2.3.0, but you have torch 2.6.0+cu118 which is incompatible.

pip install vllm --dry-run


# 遇到的问题

## 问题：flash-attn编译失败。gcc版本过低

解决方案：
1. **不要自己编译了，直接下载编译好的**。

2. ❌️升级GCC，至少需要gcc 11。但问题是，ubuntu 18.04默认的gcc版本是7。系统没有gcc-11的包了。
```
Step 1：装 gcc-11（不要覆盖系统gcc）
apt-get update
apt-get install -y gcc-11 g++-11
Step 2：指定编译器
export CC=gcc-11
export CXX=g++-11
Step 3：重新装 flash-attn
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## 模型使用了最新的flex-attention

这是`KimiAudio`加入的。这个特性在torch 2.5 / 2.6（实验性）中才有，所以torch 2.4

bash check.sh

后台运行，写入日志：

```bash
nohup bash check.sh > check.log 2>&1 &
```

## grpo是否需要wenet环境？

