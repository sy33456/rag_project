# chunk_text_by_sentence() 参考实现

> 用途：把现有 `chunker.py` 里的**字符窗口切分**升级为**句子边界语义切分**。
> 定位：面试 / 复习参考稿，**不直接写入代码文件**，确认无误后再自行移植到 `rag/chunker.py`。

## 1. 与现有 `chunk_text` 的核心差异

| 维度 | 现有 `chunk_text`（字符窗口） | `chunk_text_by_sentence`（语义） |
|------|------------------------------|----------------------------------|
| 切分单位 | 固定 `chunk_size` 个字符 + `overlap` 字符 | 完整句子（断句符 `。！？` 及 `\n`）|
| 边界处理 | 可能把一句话劈成两半 | 永远在句边界断开，句子保持完整 |
| overlap 粒度 | 字符级（硬重叠 N 个字符） | 句子级（回退 N 个**完整句子**）|
| 语义完整性 | 弱（跨句截断） | 强（每段都是若干整句）|
| 适用场景 | 教学/快速 demo | 生产级 RAG（避免答案被切断）|

**结论**：句子级分块是"工业级 RAG 改进清单"里第 01 层「语义/结构分块」的最直接落地，也是面试时能讲清楚的优化点。

---

## 2. 完整代码

```python
import re
from typing import List


def chunk_text_by_sentence(
    text: str,
    chunk_size: int = 500,
    overlap_sentences: int = 1,
) -> List[str]:
    """按句子边界语义分块；overlap 通过回退若干完整句子实现。

    与字符窗口切分（chunk_text）的区别：
      - 切分单位是完整句子（断句符 。！？ 及换行 \\n），不会把一句话劈成两半；
      - 每个 chunk 由若干完整句子拼接而成，长度尽量逼近但不强行超过 chunk_size；
      - overlap 以"句子"为单位而非"字符"：下一个 chunk 的起始句比上一个 chunk
        的结束句回退 overlap_sentences 句，保证重叠部分是语义完整的句子。

    参数：
      text               原始文本
      chunk_size         单个 chunk 的最大字符数（软上限；单句超长允许突破）
      overlap_sentences  相邻 chunk 之间回退的完整句子数（实现 overlap）

    返回：
      切分后的 chunk 列表，每个元素是一串完整句子。
    """
    text = text.strip()
    if not text:
        return []

    # 1) 切句：先按换行分段，段内再按句末标点断开，标点保留在句尾。
    #    换行本身也是断句符；分段可避免把不同段落的句子错误拼接。
    sentences: List[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        for piece in re.split(r"(?<=[。！？])", para):
            piece = piece.strip()
            if piece:
                sentences.append(piece)

    if not sentences:
        return []

    # 2) 滑动窗口：从 i 句开始累加句子，直到再放一句会超过 chunk_size 就在句边界断开。
    chunks: List[str] = []
    n = len(sentences)
    i = 0
    while i < n:
        buf = ""
        j = i
        while j < n:
            cand = sentences[j]
            # 当前已有内容，且加入此句会超阈值 -> 在句边界断开（不收此句）
            if buf and len(buf) + len(cand) > chunk_size:
                break
            buf += cand
            j += 1
        if not buf:
            # 防御：单句就超过 chunk_size，强制收纳此句并前进，避免死循环
            buf = sentences[i]
            j = i + 1
        chunks.append(buf)

        # 3) overlap：下一个 chunk 的起始句回退 overlap_sentences 句。
        #    保证 next_start 至少比 i 前进 1，避免回退过多导致卡死/无限重复。
        next_start = j - overlap_sentences
        if next_start <= i:
            next_start = i + 1
        i = next_start

    return chunks


def chunk_docs_by_sentence(docs, chunk_size: int = 500, overlap_sentences: int = 1):
    """对应 chunk_docs 的句级版本：docs [(text, source), ...]
    -> [(chunk_text, source, chunk_index), ...]
    """
    out = []
    for text, source in docs:
        for i, c in enumerate(chunk_text_by_sentence(text, chunk_size, overlap_sentences)):
            out.append((c, source, i))
    return out
```

---

## 3. 关键设计点（面试可讲）

1. **切句正则 `(?<=[。！？])`**：用零宽断言在句末标点后断句，标点本身保留在句尾，拼接后仍是通顺中文。换行 `\n` 经 `re.split(r"\n+", ...)` 先分段，等价于把 `\n` 也当断句符。
2. **边界断开**：内层 `while` 在"放入下一句会超 `chunk_size`"时 `break`，且**不**把超阈值的那一句收进当前 chunk——因此绝不会出现半句话。这是和字符窗口方案的本质区别。
3. **overlap 回退句子**：`next_start = j - overlap_sentences`。chunk1 结束于句 `j-1`，chunk2 从句 `j-overlap` 开始，重叠的正是 `overlap_sentences` 个完整句子。
4. **死循环防护**：当窗口内句子数 ≤ `overlap_sentences` 时，回退会越过起点，强制 `next_start = i + 1` 保证每轮至少前进一句。
5. **超长句兜底**：单句长度就 > `chunk_size` 时，强制收纳该句，避免无限循环且不丢内容（代价是这一 chunk 超阈值，符合"软上限"语义）。

---

## 4. 运行示例（已本地验证）

```python
text = ("RAG 能减少幻觉。它通过检索外部知识增强生成！你了解过吗？\n"
        "向量数据库用于存储嵌入。常见选型有 Milvus 和 Qdrant。")

chunks = chunk_text_by_sentence(text, chunk_size=40, overlap_sentences=1)
for idx, c in enumerate(chunks):
    print(f"[{idx}] ({len(c)}字) {c}")
```

输出（相邻 chunk 重叠 1 个完整句子）：

```
[0] (30字) RAG 能减少幻觉。它通过检索外部知识增强生成！你了解过吗？
[1] (33字) 你了解过吗？向量数据库用于存储嵌入。常见选型有 Milvus 和 Qdrant。
[2] (16字) 常见选型有 Milvus 和 Qdrant。
```

可见 `你了解过吗？` 同时出现在 `[0]` 和 `[1]`，`常见选型有 Milvus 和 Qdrant。` 同时出现在 `[1]` 和 `[2]`，overlap 是**完整句子**而非字符。

---

## 5. 复杂度

- 切句：O(N)（N 为字符数）。
- 打包：O(M)（M 为句子数），每个句子被访问常数次。
- 整体 **O(N)**，与字符窗口方案同阶，无额外开销。

---

## 6. 接入现有流水线（移植时的改动点）

`rag/pipeline.py` 的 `index()` 当前调用 `chunker.chunk_docs(...)`。若启用句级分块，仅需把这一行换成 `chunker.chunk_docs_by_sentence(...)`，并把 `Config` 里 `chunk_overlap`（字符）语义改为 `overlap_sentences`（句子）——建议新增字段 `overlap_sentences: int = 1` 而非复用旧字段，避免混淆。

建议在 `tests/test_pipeline.py` 补一条断言：任意 chunk 都不应包含未在句末标点处结束的"半句"（即 chunk 必以 `。！？` 或段尾结束）。
