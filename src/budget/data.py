"""数据获取、划分与防泄漏（文档 04 节；M2 实现）。

职责：
- 获取 MBPP sanitized 配置，记录数据版本、下载日期与文件校验值
  （本机直连 huggingface.co 不通，走 hf-mirror）；
- 按官方 ID 划分：train 601–974（120）、valid 511–600（43）、
  test 11–510（257）、prompt 1–10（7，默认排除）；保留原始 ID、
  排除理由与新计数，不静默补题或挪用验证集；
- 生成端只读 task_id / prompt / signature；判题端单独存
  code / test_imports / test_list，禁止参考解、断言、预期输出进入模型输入；
- 用 seed 1224 打乱训练题：前 10 题做流程检查，前 100 题做可选诊断。

规划接口（M2 实现）：
- extract_signature(code) -> str       # 用 ast 找唯一入口函数名与参数
- prepare(dataset, config, seed)       # 产出 data/manifest.json 等
- cmd_prepare(args) -> int             # `python -m budget prepare` 的入口

本文件目前只有说明，M2 起填充实现。
"""
