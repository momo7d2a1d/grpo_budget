"""训练器：优势、裁剪损失、LoRA 更新、预算结算与断点恢复（文档 08、09 节；阶段 2 实现）。

已核实的环境注意点（阶段 2 开工前再确认）：
- Qwen3.5-2B 是混合架构：24 层中 18 层 linear_attn + 6 层 self_attn，
  词表 248320，另有 vision tower 与 mtp 层需要冻结并排除在 LoRA 之外；
- 新旧概率口径必须一致（温度 1、无 top-k / top-p 截断），
  首次更新前相同权重的比率应接近 1；
- 追加得到的八份只算一次组均值，按访问组号聚合，禁止用固定 reshape 拆成两个四份组；
- 同奖组（方差为零）优势为零；整批无信号时跳过优化器与学习率更新，仍计采样量与时间。

规划接口（阶段 2 实现）：
- compute_advantage(rewards) -> Tensor   # A_i = (r_i - m) / (s + 1e-6)，s=0 整组置零
- token_level_loss(...)                  # -min(ratio*A, clip(ratio, 0.8, 1.2)*A)
- train_step(...) / save_checkpoint(...) / load_checkpoint(...)

本文件目前只有说明，阶段 2 起填充实现。
"""
