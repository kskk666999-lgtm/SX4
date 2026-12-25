import os, json, time, math, re, threading, random, statistics
from pathlib import Path
from contextlib import nullcontext

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
paths = {"base":sys.argv[1], "adapter":str(Path(__file__).resolve().parent)}
base, adapter = map(Path, [paths["base"], paths["adapter"]])
model = tok = None
cancel = threading.Event()
lock = threading.Lock()
state = dict(status="未加载", lora=False, speed=None)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}


def tensors(p, prefix=""):
    with p.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 1 < size < 100_000_000:
            raise ValueError("文件头异常")
        head = json.loads(f.read(size))
        return sum(
            math.prod(v["shape"])
            for k, v in head.items()
            if k != "__metadata__" and k.startswith(prefix)
        )


def info():
    c = read(adapter / "adapter_config.json")
    tr = read(adapter / "trainer_state.json")
    meta = read(adapter / "training.json")
    w = adapter / "adapter_model.safetensors"
    files = set(
        read(base / "model.safetensors.index.json").get("weight_map", {}).values()
    ) or {"model.safetensors"}
    ready = all((base / n).is_file() for n in [*files, "config.json", "tokenizer.json"])
    a = tensors(w) if w.exists() else None
    b = sum(tensors(base / n) for n in files) if ready else None
    text_count = (
        sum(tensors(base / n, "model.language_model.") for n in files)
        if ready
        else None
    )
    return dict(
        **state,
        base=ready,
        adapter=bool(c and a),
        paths=paths,
        details={
            "检查点总参数": b,
            "语言基座参数": text_count,
            "适配器参数": a,
            "占语言基座比例": f"{100 * a / text_count:.5f}%"
            if a and text_count
            else None,
            "Rank": c.get("r"),
            "Alpha": c.get("lora_alpha"),
            "Dropout": c.get("lora_dropout"),
            "Target Modules": c.get("target_modules"),
            "权重字节": w.stat().st_size if a else None,
            "训练步数": tr.get("global_step", meta.get("steps")),
            "训练样本": meta.get("samples"),
            "学习率": meta.get("lr"),
            "最近训练损失": next(
                (v["loss"] for v in reversed(tr.get("log_history", [])) if "loss" in v),
                meta.get("loss"),
            ),
            "适配器声明基座": c.get("base_model_name_or_path"),
        },
    )


def load(need):
    global model, tok
    data = info()
    if not data["base"]:
        raise ValueError("基座文件不完整，请检查 paths.json")
    if need and not data["adapter"]:
        raise ValueError("未找到 SX4 适配器及配置，请检查 paths.json")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    if model is None:
        state.update(status="加载 NF4")
        from transformers import (
            AutoTokenizer,
            Qwen3_5ForConditionalGeneration,
            BitsAndBytesConfig,
        )

        tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base,
            local_files_only=True,
            use_kernels=False,
            attn_implementation="sdpa",
            quantization_config=quant,
            device_map={"": 0},
            dtype=torch.float16,
        ).eval()
    if need and not hasattr(model, "sx4_attached"):
        from peft import PeftModel

        step = data["details"]["训练步数"]
        if step is not None and int(step) != 32:
            raise ValueError("训练步数与 SX4 不符")
        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False, local_files_only=True
        ).eval()
        from safetensors.torch import load_file
        from peft import get_peft_model_state_dict

        src = load_file(str(adapter / "adapter_model.safetensors"))
        actual = get_peft_model_state_dict(model, save_embedding_layers=False)
        if len(src) != 96 or any(
            k not in actual or not torch.equal(v, actual[k].detach().cpu())
            for k, v in src.items()
        ):
            model = None
            raise RuntimeError("适配器张量校验失败，已停止推理")
        state["verified"] = len(src)
        model.sx4_attached = True
    state.update(status="已加载", lora=need)
    if hasattr(model, "sx4_attached"):
        (
            model.base_model.enable_adapter_layers
            if need
            else model.base_model.disable_adapter_layers
        )()


import unicodedata
from fractions import Fraction
def score(text, ref, cut=False):
    if cut or ref is None:
        return False if ref is not None else None
    v = (
        unicodedata.normalize("NFKC", text)
        .strip()
        .replace("−", "-")
        .rpartition("【最终答案】")[2]
        .strip()
    )
    try:
        return Fraction(v) == Fraction(ref)
    except (ValueError, ZeroDivisionError):
        return False




def infer(q, i, t, a, ref=None):
    import torch

    load(bool(i))
    prompt = tok.apply_chat_template(
        [
            dict(
                role="user",
                content=(
                    "请独立解答下面的数学题。写出简洁的计算或推断依据。最后另起一行写【最终答案】，后面只填一个整数，不写单位。\n"
                    + q
                )
                if ref is not None
                else (q + "\n请给出简洁的解答，最后另起一行写【最终答案】和结果。"),
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(t),
    )
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    end = tok.convert_tokens_to_ids("</think>")
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.add(tok.eos_token_id)
    th = []
    ans = []
    thinking = bool(t)
    cache = None
    first = None
    r = dict(i=i, cap=False, cut=False, ok=None)
    state.update(status="推理中")
    yield dict(i=i, stage="准备输入")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        while not cancel.is_set():
            out = model(
                input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = out.past_key_values
            y = out.logits[0, -1].argmax().item()
            now = time.perf_counter()
            if first is None:
                first = now - start
            done = y in stops
            nxt = [y]
            if done:
                r["cut"] = thinking
            elif thinking:
                if y == end:
                    thinking = False
                else:
                    th.append(y)
                    if len(th) >= t:
                        r["cap"] = True
                        thinking = False
                        nxt.append(end)
            else:
                ans.append(y)
                if len(ans) >= a:
                    r["cut"] = True
                    done = True
            n = len(th) + len(ans)
            if done or n % 2 == 0 or n == 1:
                speed = n / (now - start)
                state.update(speed=round(speed, 2))
                txt = tok.decode(ans, skip_special_tokens=True)
                yield dict(
                    **{**r, "ok": score(txt, ref, r["cut"]) if done else None},
                    stage="已完成" if done else ("思考中" if thinking else "回答中"),
                    t=len(th),
                    a=len(ans),
                    thinking=tok.decode(th, skip_special_tokens=True),
                    output=txt,
                    seconds=now - start,
                    ttft=first,
                    speed=speed,
                    vram=round(
                        torch.cuda.mem_get_info()[1] / 2**20
                        - torch.cuda.mem_get_info()[0] / 2**20
                    ),
                )
            if done:
                break
            x = torch.tensor([nxt], device="cuda")



if __name__ == '__main__':
    q=sys.argv[2] if len(sys.argv)>2 else '计算 7 加 8。'
    for i in [0,1]:
        for r in infer(q,i,0,128):
            pass
        print('SX4' if i else 'Qwen',r['output'], 'cut=',r['cut'])
    print('Verified tensors:',state['verified'])
