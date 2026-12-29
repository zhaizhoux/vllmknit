# vllmknit

**纯 Go 零依赖 vLLM 生产推理启动配置 10 项安全/性能体检 CLI（`VM001`–`VM010`）与 GPU/负载参数调优生成器。**

在将大模型部署到昂贵 GPU 集群之前，拦截无鉴权裸奔接口、未锁 `--revision` 的 `--trust-remote-code`、易触发 CUDA OOM 的 `--gpu-memory-utilization`、未开 `--enable-prefix-caching`、不完整工具调用参数与非 2 的幂张量并行配置。

## 快速开始

```bash
go install github.com/zhaizhoux/vllmknit/cmd/vllmknit@latest

# 1) 100% 离线体验体检 → 调优 → 自检演示
vllmknit demo

# 2) 在 CI 中审计 vLLM 启动脚本 / YAML
vllmknit lint ./deploy/vllm-serve.sh --fail-on high

# 3) 生成 100/100 生产加固启动命令
vllmknit tune --model Qwen/Qwen2.5-Coder-32B-Instruct --gpu h100-80 --gpus 2 --workload agent
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
