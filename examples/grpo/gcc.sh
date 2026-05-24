# 强制 DeepSpeed 使用 conda gcc

export CC=$CONDA_PREFIX/bin/gcc
export CXX=$CONDA_PREFIX/bin/g++

$CC --version
$CXX --version