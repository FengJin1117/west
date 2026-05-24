# 1️⃣ PyTorch & CUDA（runtime）
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('is_available:', torch.cuda.is_available())"

# 2️⃣ CUDA toolkit（编译用）
nvcc -V || echo "no nvcc"

# 3️⃣ GPU & driver
nvidia-smi

# 4️⃣ GCC / G++
gcc --version
g++ --version

# 5️⃣ Python / pip
python -V
pip -V

# 6️⃣ 编译相关环境变量（很关键）
echo "CC=$CC"
echo "CXX=$CXX"
echo "CUDA_HOME=$CUDA_HOME"
echo "PATH=$PATH" | tr ':' '\n' | grep cuda || true
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

# 7️⃣ 看看到底是谁引入了 pesq
pipdeptree | grep -i pesq -A 5 || echo "no pipdeptree or no pesq found"