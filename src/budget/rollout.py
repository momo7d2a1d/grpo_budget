"""按指定权重生成候选（文档 05、06 节）。

本模块提供：
- derive_seed(...)：把若干片段（种子、标签、题号、序号…）稳定派生为一个整数种子
  （用 sha256，跨进程可复现；内置 hash() 受 PYTHONHASHSEED 影响，不能用）；
- build_prompt(problem, signature)：文档 05 节的三行提示模板（自建样例与真实题共用）；
- completion_stats(...)：由新生成的 token 序列判定 (生成长度, 是否截断)；
- sample_seed_for(...)：按「批次和题号」派生一份样本的随机种子（文档 06 节）；
- RolloutSample：一份生成结果的结构（模拟与真实共用）；
- MockRollout：确定性的模拟生成器——不加载模型、不出网（无 GPU 离线测试用）；
- RealRollout：Qwen3.5-2B 的纯文本、非思考模式真实生成器（阶段 1，云端用；
  torch / transformers 属于 [train] 可选组，只在构造 RealRollout 时才导入）。
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 文档 05 节提示模板第一行；真实题目只替换题意与函数签名（三行依次为：指令、题意、签名）
PROMPT_HEADER = "Write a Python 3 function. Return only code, including any imports."
PROMPT_SIGNATURE_LINE = "Use this exact signature: {}"

# 模拟生成器的默认参数（只用于模拟世界，不代表真实模型行为）
MOCK_MIN_TOKENS = 8      # 模拟回答的最短 token 数
MOCK_MAX_TOKENS = 360    # 模拟回答的最长 token 数（截断时取 max_new_tokens）
MOCK_TRUNC_RATE = 0.0    # 默认不截断；测试里调成 1.0 覆盖 truncated 状态


def derive_seed(*parts: object) -> int:
    """把若干片段（种子、标签、题号、序号……）稳定派生为一个 64 位整数种子。

    用 sha256 而不是内置 hash()：后者受 PYTHONHASHSEED 影响，跨进程不可复现。
    """
    payload = ":".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_prompt(problem: str, signature: str) -> str:
    """按文档 05 节模板拼出用户消息的正文（不含聊天模板的系统/角色包装）。

    三行：固定指令 / 题意 / 签名要求。题意与签名只取题面字段（data/prompts/*.jsonl），
    保证不会混入参考解、断言或预期输出。
    """
    return (
        f"{PROMPT_HEADER}\n"
        f"{problem.strip()}\n"
        f"{PROMPT_SIGNATURE_LINE.format(signature.strip())}"
    )


def completion_stats(
    completion_ids: Sequence[int], eos_token_id: int | None, max_new_tokens: int
) -> tuple[int, bool]:
    """由「新生成的 token id 序列」判定 (生成长度, 是否截断)。

    文档 05 节：truncated 是「撞到 max_new_tokens 上限仍没出现结束标记」的样本
    （首版按失败计 0，保留实际生成长度）。见到 EOS 说明模型自己收尾，不算截断。
    """
    tokens = len(completion_ids)
    stopped = eos_token_id is not None and eos_token_id in completion_ids
    return tokens, (not stopped)


def sample_seed_for(seed: int, task_id: int, batch_idx: int, slot: int) -> int:
    """按「批次和题号」派生一份样本的随机种子（文档 06 节）。

    不同批次、不同序号、不同题号派生出不同种子，互不复用同一条随机流。
    取 63 位是为了稳稳落在 torch.manual_seed 的可用范围 [0, 2^63) 内。
    """
    return derive_seed(seed, "pilot", task_id, batch_idx, slot) % (1 << 63)


@dataclass(frozen=True)
class RolloutSample:
    """一份生成结果（模拟与真实共用这个结构）。

    字段:
        task_id:           题号
        access_idx:        该题第几次被访问（0 是首轮建历史，之后每批 +1；预实验里就是批号）
        slot:              该批 4 份里的序号 0..3
        sample_seed:       该份样本的派生随机种子（写进 events/manifest 便于追溯）
        text:              生成内容（模拟为占位文本；真实为模型解码出的文本）
        completion_tokens: 生成长度（新生成的 token 数）
        truncated:         是否达到 max_new_tokens 仍没见结束标记（被截断）
        elapsed_ms:        生成耗时（模拟为确定值；真实为实测）
        prompt_tokens:     提示部分 token 数（模拟为 0；真实生成填写）
    """

    task_id: int
    access_idx: int
    slot: int
    sample_seed: int
    text: str
    completion_tokens: int
    truncated: bool
    elapsed_ms: float
    prompt_tokens: int = 0


class MockRollout:
    """确定性的模拟生成器：同一组输入永远得到同一份样本。

    用它在没有 GPU 的机器上把「选题 -> 生成 -> 判题 -> 记账」的闭环跑通。
    """

    def __init__(
        self,
        seed: int,
        tag: str = "mock",
        trunc_rate: float = MOCK_TRUNC_RATE,
        max_new_tokens: int = 384,
        min_tokens: int = MOCK_MIN_TOKENS,
        max_tokens: int = MOCK_MAX_TOKENS,
    ) -> None:
        self.seed = seed
        self.tag = tag
        self.trunc_rate = trunc_rate
        self.max_new_tokens = max_new_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def generate(self, task_id: int, access_idx: int, slot: int) -> RolloutSample:
        """生成一份模拟回答。同一 (seed, tag, task_id, access_idx, slot) 永远一致。"""
        sample_seed = derive_seed(self.seed, self.tag, "sample", task_id, access_idx, slot)
        rng = random.Random(sample_seed)
        truncated = rng.random() < self.trunc_rate
        if truncated:
            # 截断：长度正好顶到上限
            tokens = self.max_new_tokens
        else:
            tokens = rng.randint(self.min_tokens, min(self.max_tokens, self.max_new_tokens - 1))
        elapsed_ms = round(tokens * 0.05 * (0.8 + 0.4 * rng.random()), 2)
        text = f"<mock completion task={task_id} access={access_idx} slot={slot}>"
        return RolloutSample(
            task_id=task_id,
            access_idx=access_idx,
            slot=slot,
            sample_seed=sample_seed,
            text=text,
            completion_tokens=tokens,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# 真实生成器（阶段 1；只在云端构造，离线测试不导入 torch）
# ---------------------------------------------------------------------------


def _first_int(value: Any) -> int | None:
    """把 int / list[int] / None 统一成 int | None（config 里的 eos_token_id 可能是列表）。"""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else None
    return int(value)


def _from_pretrained(cls: Any, model_dir: str | Path, torch_dtype: Any) -> Any:
    """兼容 transformers v5 的 dtype= 与旧版的 torch_dtype= 两种写法。"""
    try:
        return cls.from_pretrained(str(model_dir), dtype=torch_dtype, low_cpu_mem_usage=True)
    except TypeError:
        return cls.from_pretrained(str(model_dir), torch_dtype=torch_dtype, low_cpu_mem_usage=True)


def _load_model(transformers: Any, model_dir: str | Path, torch_dtype: Any) -> Any:
    """按 Auto 类依次尝试加载。

    Qwen3.5-2B 是带视觉编码器的条件生成模型（Qwen3_5ForConditionalGeneration），
    先试 AutoModelForImageTextToText（该类在 v5 的注册类），不行再退回
    AutoModelForCausalLM；都失败时把所有错误一起抛出来便于排查。
    """
    errors: list[str] = []
    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return _from_pretrained(cls, model_dir, torch_dtype)
        except Exception as exc:  # 记下原因，换下一个类
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("加载模型失败（Qwen3.5-2B 需要 transformers v5）：" + " | ".join(errors))


class RealRollout:
    """Qwen3.5-2B 真实生成器：纯文本输入、关闭思考模式（文档 05、06 节）。

    - 只在构造时导入 torch / transformers（[train] 可选组），离线环境 import 本模块不受影响；
    - 聊天模板用 apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)；
      模板不认识 enable_thinking 时直接报错，避免悄悄跑进思考模式；
    - 每份样本：torch.manual_seed(sample_seed_for(seed, 题号, 批号, 序号)) 后单份生成，
      一份一调用、随机流互不串扰（文档 06 节：不同批次不复用同一随机流）。
    """

    def __init__(
        self,
        model_dir: str | Path,
        task_inputs: Mapping[int, Mapping[str, str]],
        *,
        seed: int,
        max_new_tokens: int = 384,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 20,
        dtype: str = "bfloat16",
        device: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        try:
            import torch
            import transformers
            from transformers import AutoTokenizer
        except ImportError as exc:  # 没装训练依赖时的明确提示
            raise ImportError('真实生成需要 torch 与 transformers：python -m pip install -e ".[train]"') from exc

        self._torch = torch
        self.seed = int(seed)
        self.task_inputs = task_inputs          # task_id -> {"prompt": ..., "signature": ...}
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.dtype = dtype
        self.enable_thinking = bool(enable_thinking)
        # 没有显式指定设备时：有 GPU 用 cuda，否则退回 cpu（云端应为 cuda）
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ---- 加载分词器与模型 ----
        torch_dtype = getattr(torch, dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = _load_model(transformers, model_dir, torch_dtype)
        self._model.to(self.device)
        self._model.eval()

        # ---- 记录聊天模板与终止标记（文档 05/06 节：留存模板与终止标记）----
        self.chat_template_text = getattr(self._tokenizer, "chat_template", None) or ""
        self.eos_token_id = _first_int(getattr(self._tokenizer, "eos_token_id", None))
        if self.eos_token_id is None:
            self.eos_token_id = _first_int(getattr(self._model.config, "eos_token_id", None))
        pad = _first_int(getattr(self._tokenizer, "pad_token_id", None))
        self.pad_token_id = pad if pad is not None else self.eos_token_id

    # -- 提示渲染 ---------------------------------------------------------

    def render_chat_text(self, task_id: int) -> str:
        """把一道题渲染成聊天模板文本（用户消息 = build_prompt 的三行）。"""
        info = self.task_inputs[task_id]
        messages = [{"role": "user", "content": build_prompt(info["prompt"], info["signature"])}]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError as exc:
            raise RuntimeError(
                "聊天模板不接受 enable_thinking 参数：请确认用的是 Qwen3.5 模板且 transformers>=5"
            ) from exc

    # -- 单份生成 ---------------------------------------------------------

    def generate(self, task_id: int, batch_idx: int, slot: int) -> RolloutSample:
        """生成一份样本。同一 (seed, 题号, 批号, 序号) 在同一环境下可复现。"""
        torch = self._torch
        chat_text = self.render_chat_text(task_id)
        encoded = self._tokenizer(chat_text, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        prompt_tokens = int(input_ids.shape[1])

        # 每份样本一条独立随机流（按批次和题号派生）
        sample_seed = sample_seed_for(self.seed, task_id, batch_idx, slot)
        torch.manual_seed(sample_seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(sample_seed)

        start = time.perf_counter()
        with torch.inference_mode():
            output = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                pad_token_id=self.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        completion_ids = output[0, prompt_tokens:].tolist()
        text = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
        completion_tokens, truncated = completion_stats(
            completion_ids, self.eos_token_id, self.max_new_tokens
        )
        return RolloutSample(
            task_id=task_id,
            access_idx=batch_idx,
            slot=slot,
            sample_seed=sample_seed,
            text=text,
            completion_tokens=completion_tokens,
            truncated=truncated,
            elapsed_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
        )

    # -- 元信息 -----------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        """给 manifest 用的生成配置摘要（模板 hash、终止标记、解码参数）。"""
        return {
            "dtype": self.dtype,
            "device": self.device,
            "enable_thinking": self.enable_thinking,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "chat_template_sha256": hashlib.sha256(self.chat_template_text.encode("utf-8")).hexdigest(),
            "chat_template_chars": len(self.chat_template_text),
        }

    def peak_vram_bytes(self) -> int:
        """本进程在 GPU 上的峰值显存占用（字节；CPU 上为 0）。"""
        torch = self._torch
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
        return 0
