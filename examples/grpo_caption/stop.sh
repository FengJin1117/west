#!/bin/bash

echo "Stopping GRPO training..."
pkill -15 -f train_grpo.py
pkill -15 -f torchrun

echo "Stopping vLLM..."
pkill -15 -f "vllm serve"

sleep 10

echo "Force cleanup if needed..."
pkill -9 -f train_grpo.py
pkill -9 -f torchrun
pkill -9 -f "vllm serve"

rm -f pids/train.pid pids/vllm.pid

nvidia-smi