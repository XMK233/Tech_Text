#!/usr/bin/env python3
"""PPT(正文+备注)文本提取 + ChatTTS 按需单句合成 + 音色管理 + HTTP 访问。

- 文本：GET /  网页浏览；GET /api/slides 返回全部文本(JSON)；GET /api/text 返回纯文本
- 编辑：POST /api/slides/update 把编辑后的段落写回原 pptx（首次写回前自动备份为 *.bak.pptx）
- 语音：GET /api/tts?text=某一句  即时合成并返回 wav（按“音色参数+文本”缓存，改字/改音色自动失效）
- 音色：GET/POST /api/voice 读写音色配置；GET /api/voice/preview 试听某组音色参数

关于数字/百分号：ChatTTS 不自带文本正则化(TN)，数字、%、+、~、pp 等符号没有稳定发音，
因此合成前统一做一层中文读法转换（见 normalize_text）。可用 --no-normalize 关闭。

不会一次性合成全部文本，只在播放某一句话时按需合成。
PPT 文本每次都重新读取文件，改完 PPT 刷新页面即可生效，无需重启服务。

用法：
    python app.py --pptx "xxx.pptx" --port 8866
"""
import argparse
import hashlib
import json
import os
import re
import threading

from flask import Flask, Response, jsonify, request, send_file

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PPTX = "/mnt/d/forCoding_code/Tech_Text/20260921__优化故事/项目故事ppt/xmk故事-202610.pptx"
DEFAULT_MODEL = "/mnt/d/forCoding_data/ML_Tryout/LLM/20240604_ChatTTS/trained_models/chatTTS"
SAMPLE_RATE = 24000
GEN_SEED = 425          # 生成阶段固定随机种子，保证同一音色在不同句子间保持一致
_SCHEMA = "v2"          # 缓存格式版本，算法变更时递增以失效旧缓存

# 音色默认配置：seedA/seedB 决定音色，mix 为 B 的混合比例(0=纯A,1=纯B)
VOICE_DEFAULT = {
    "seedA": 47,
    "seedB": 47,
    "mix": 0.0,
    "temperature": 0.3,
    "top_P": 0.7,
    "top_K": 20,
}
VOICE_PATH = os.path.join(HERE, "voice.json")

app = Flask(__name__)
CFG = {}


# ================= 文本规范化（ChatTTS 缺 TN，需自行转中文读法） =================
_CN_DIGIT = "零一二三四五六七八九"
_CN_UNIT = ["", "十", "百", "千"]
_CN_BIG = ["", "万", "亿", "兆"]


def _int_to_cn(n):
    """整数 → 中文读法，正确处理跨“万/亿”组的补零，如 10005 → 一万零五。"""
    if n == 0:
        return "零"
    s = str(n)
    s = "0" * ((-len(s)) % 4) + s  # 左侧补 0 到 4 的整数倍
    groups = [s[i:i + 4] for i in range(0, len(s), 4)]  # 高位 → 低位
    out = ""
    for gi, g in enumerate(groups):
        big = len(groups) - 1 - gi
        gnum = int(g)
        if gnum == 0:
            if out and not out.endswith("零"):
                out += "零"
            continue
        seg, zero_pending, started = "", False, False
        for i, ch in enumerate(g):
            d = int(ch)
            pos = 3 - i
            if d == 0:
                if started:
                    zero_pending = True
            else:
                if zero_pending:
                    seg += "零"
                    zero_pending = False
                seg += _CN_DIGIT[d] + _CN_UNIT[pos]
                started = True
        if out and gnum < 1000:  # 本组有效位不足 4 位，需与高位之间补零
            out += "零"
        out += seg + _CN_BIG[big]
    out = out.rstrip("零") or "零"
    if out.startswith("一十"):  # 10~19 读“十几”而非“一十几”
        out = out[1:]
    return out


def _num_to_cn(s):
    if "." in s:
        a, b = s.split(".", 1)
        return _int_to_cn(int(a)) + "点" + "".join(_CN_DIGIT[int(c)] for c in b)
    return _int_to_cn(int(s))


_NUM = r"\d+(?:\.\d+)?"


def normalize_text(text):
    """把数字与常见符号转成中文读法（%→百分之, 80+→八十多, 3~3.5→三到三点五, pp→百分点）。"""
    text = text.replace("％", "%")
    text = re.sub(r"(?<=\d)\s*pp(?![a-zA-Z])", "百分点", text, flags=re.IGNORECASE)
    text = re.sub(rf"({_NUM})\s*%", lambda m: "百分之" + _num_to_cn(m.group(1)), text)
    text = re.sub(rf"({_NUM})\s*\+", lambda m: _num_to_cn(m.group(1)) + "多", text)
    text = re.sub(rf"({_NUM})\s*[~～]\s*({_NUM})",
                  lambda m: _num_to_cn(m.group(1)) + "到" + _num_to_cn(m.group(2)), text)
    text = re.sub(_NUM, lambda m: _num_to_cn(m.group(0)), text)
    return text


# ================= PPT 文本提取 / 写回 =================
# 每个可编辑的“段落”有一个定位 ID：
#   正文：b:{形状序号}:{段落序号}
#   备注：n:{段落序号}
# 段落序号为文本框内的真实下标（含空段落），保证写回时能精确定位。
_PPTX_LOCK = threading.Lock()


def _iter_paragraphs(slide):
    """产出 (段落ID, paragraph 对象)。正文按形状顺序，其后是备注。"""
    for si, shape in enumerate(slide.shapes):
        if shape.has_text_frame:
            for pi, para in enumerate(shape.text_frame.paragraphs):
                yield f"b:{si}:{pi}", para
    if slide.has_notes_slide:
        for pi, para in enumerate(slide.notes_slide.notes_text_frame.paragraphs):
            yield f"n:{pi}", para


def extract_slides(pptx_path):
    from pptx import Presentation

    if not os.path.exists(pptx_path):
        raise FileNotFoundError(pptx_path)
    prs = Presentation(pptx_path)
    slides = []
    for i, slide in enumerate(prs.slides, start=1):
        nodes = []
        for node_id, para in _iter_paragraphs(slide):
            text = para.text.strip()
            if text:
                nodes.append({"id": node_id, "kind": "notes" if node_id[0] == "n" else "body",
                              "text": text})
        slides.append({"index": i, "nodes": nodes})
    return slides


def _set_para_text(para, text):
    """原地改写段落文字，并尽量沿用原有字体/样式。

    做法：比较新旧文本，只删除真正变化的那一段，未变化的前后缀文字原样留在各自
    的 run 里；新增的文字写入变化起点所在的 run，从而沿用该处原有的字体格式。
    这样多 run 段落（同一段内混排多种样式）也不会被整体重置成首个 run 的样式。
    """
    runs = para.runs
    if not runs:
        para.add_run().text = text
        return
    old_texts = [r.text for r in runs]
    old = "".join(old_texts)
    if old == text:
        return
    n_old, n_new = len(old), len(text)
    p = 0                                   # 最长公共前缀
    while p < n_old and p < n_new and old[p] == text[p]:
        p += 1
    s = 0                                   # 最长公共后缀（不与前缀重叠）
    while s < n_old - p and s < n_new - p and old[n_old - 1 - s] == text[n_new - 1 - s]:
        s += 1
    mid = text[p:n_new - s]                 # 新插入/替换的文本
    end = n_old - s                         # 旧文本中待删除区间 [p, end)
    owners = []                             # 旧文本每个字符所属 run 的下标
    for ri, t in enumerate(old_texts):
        owners.extend([ri] * len(t))
    if p < n_old:
        owner = owners[p]
    elif owners:
        owner = owners[-1]
    else:
        owner = 0
    new_owners = owners[:p] + [owner] * len(mid) + owners[end:]
    new_chars = old[:p] + mid + old[end:]
    new_texts = [""] * len(runs)
    for ch, ri in zip(new_chars, new_owners):
        new_texts[ri] += ch
    for r, t in zip(runs, new_texts):
        if r.text != t:
            r.text = t


def apply_updates(pptx_path, updates):
    """把 [{slide, id, text}] 写回 pptx（首次写回前备份原文件）。返回生效条数。"""
    from shutil import copyfile
    from pptx import Presentation

    with _PPTX_LOCK:
        base, ext = os.path.splitext(pptx_path)
        bak = base + ".bak" + ext
        if not os.path.exists(bak):
            copyfile(pptx_path, bak)
        prs = Presentation(pptx_path)
        by_slide = {}
        for u in updates:
            by_slide.setdefault(int(u["slide"]), []).append(u)
        applied = 0
        for slide_no, us in by_slide.items():
            if not (1 <= slide_no <= len(prs.slides)):
                continue
            pmap = dict(_iter_paragraphs(prs.slides[slide_no - 1]))
            for u in us:
                para = pmap.get(u.get("id"))
                if para is None:
                    continue
                _set_para_text(para, str(u.get("text", "")))
                applied += 1
        if applied:
            prs.save(pptx_path)
    return applied


# ================= 音色配置读写 =================
def clean_voice(cfg):
    d = dict(VOICE_DEFAULT)
    for k in VOICE_DEFAULT:
        if cfg.get(k) is not None:
            d[k] = cfg[k]
    d["seedA"] = int(d["seedA"])
    d["seedB"] = int(d["seedB"])
    d["mix"] = round(min(max(float(d["mix"]), 0.0), 1.0), 3)
    d["temperature"] = round(min(max(float(d["temperature"]), 0.05), 1.5), 3)
    d["top_P"] = round(min(max(float(d["top_P"]), 0.05), 1.0), 3)
    d["top_K"] = int(min(max(int(d["top_K"]), 1), 100))
    return d


def load_voice():
    if os.path.exists(VOICE_PATH):
        with open(VOICE_PATH, encoding="utf-8") as f:
            return clean_voice(json.load(f))
    return dict(VOICE_DEFAULT)


def save_voice(cfg):
    d = clean_voice(cfg)
    with open(VOICE_PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    return d


# ================= PPT 文件列表 / 切换 =================
PPTX_STATE_PATH = os.path.join(HERE, "pptx_state.json")


def _pptx_dir():
    return os.path.dirname(CFG["pptx"])


def list_pptx():
    """列出当前 ppt 所在目录下的可选 pptx（排除备份 *.bak.pptx 与临时文件）。"""
    out = []
    try:
        names = os.listdir(_pptx_dir())
    except OSError:
        return out
    for name in names:
        low = name.lower()
        if not low.endswith(".pptx") or ".bak" in low or low.startswith(("~$", ".")):
            continue
        p = os.path.join(_pptx_dir(), name)
        try:
            st = os.stat(p)
        except OSError:
            continue
        out.append({"name": name, "mtime": int(st.st_mtime), "size": st.st_size})
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def load_pptx_choice():
    try:
        with open(PPTX_STATE_PATH, encoding="utf-8") as f:
            return json.load(f).get("pptx")
    except Exception:
        return None


def save_pptx_choice(path):
    with open(PPTX_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump({"pptx": path}, f, ensure_ascii=False, indent=2)


# ================= ChatTTS 按需合成 =================
class TTSEngine:
    """懒加载 ChatTTS；音色由 seed 决定并常驻；按“音色参数签名 + 规范化文本”缓存。"""

    def __init__(self, model_path, cache_dir, device="cuda", compile=False, normalize=True,
                 cache_max_mb=500):
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.device = device
        self.compile = compile
        self.normalize = normalize
        self.voice = load_voice()
        self.cache_max_bytes = int(cache_max_mb * 1024 * 1024) if cache_max_mb and cache_max_mb > 0 else 0
        os.makedirs(cache_dir, exist_ok=True)
        self._chat = None
        self._spk_cache = {}
        self._lock = threading.Lock()

    def _load(self):
        if self._chat is not None:
            return
        with self._lock:
            if self._chat is not None:
                return
            import ChatTTS
            chat = ChatTTS.Chat()
            chat.load(device=self.device, compile=self.compile,
                      source="custom", custom_path=self.model_path)
            self._chat = chat
            print("[tts] 模型加载完成:", self.model_path, flush=True)

    def load(self):
        """显式加载模型，供服务启动时调用，避免第一个请求才等待加载。"""
        self._load()

    def _embed(self, seed):
        """seed → 说话人向量（同一 seed 恒定，可复现音色）。"""
        seed = int(seed)
        if seed not in self._spk_cache:
            import torch
            torch.manual_seed(seed)
            self._spk_cache[seed] = self._chat.sample_random_speaker()
        return self._spk_cache[seed]

    def _spk(self, voice):
        """返回说话人向量：mix=0 时直接用 seedA 的编码串；否则解码后线性插值。"""
        a = self._embed(voice["seedA"])
        mix = float(voice["mix"])
        if mix <= 0:
            return a
        b = self._embed(voice["seedB"])
        import numpy as np
        import torch

        ea = self._chat.speaker._decode(a).astype(np.float32)
        eb = self._chat.speaker._decode(b).astype(np.float32)
        emb = ((1 - mix) * ea + mix * eb).astype(np.float16)
        return torch.from_numpy(np.ascontiguousarray(emb))

    def _params(self, voice):
        import ChatTTS
        return ChatTTS.Chat.InferCodeParams(
            spk_emb=self._spk(voice),
            temperature=float(voice["temperature"]),
            top_P=float(voice["top_P"]),
            top_K=int(voice["top_K"]),
            manual_seed=GEN_SEED,  # 固定生成采样，避免同一音色在不同句子间漂移
        )

    @staticmethod
    def _sig(voice):
        keys = ("seedA", "seedB", "mix", "temperature", "top_P", "top_K")
        return _SCHEMA + json.dumps({k: voice[k] for k in keys}, sort_keys=True)

    # ---- 缓存管理（LRU，超出上限优先删最久未用的） ----
    def _list_files(self):
        out = []
        try:
            names = os.listdir(self.cache_dir)
        except OSError:
            return out
        for name in names:
            if not name.endswith(".wav"):
                continue
            p = os.path.join(self.cache_dir, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out.append((p, st.st_mtime, st.st_size))
        return out

    def cache_stats(self):
        files = self._list_files()
        return {"count": len(files), "bytes": sum(f[2] for f in files),
                "max_bytes": self.cache_max_bytes}

    def _touch(self, path):
        """命中缓存时刷新访问时间，使最久未用的优先被回收。"""
        try:
            os.utime(path, None)
        except OSError:
            pass

    def _evict(self):
        """总大小超过上限时，按最久未用(mtime)删除，直到降到 90% 上限以内。"""
        if self.cache_max_bytes <= 0:
            return
        files = self._list_files()
        total = sum(f[2] for f in files)
        if total <= self.cache_max_bytes:
            return
        files.sort(key=lambda x: x[1])  # 最旧的在前
        target = int(self.cache_max_bytes * 0.9)
        removed = 0
        for p, _mt, sz in files:
            if total <= target:
                break
            try:
                os.remove(p)
                total -= sz
                removed += 1
            except OSError:
                pass
        if removed:
            print(f"[cache] 超限，清理 {removed} 个最旧音频，剩余 {total / 1048576:.1f} MB", flush=True)

    def synth(self, text, voice=None):
        """合成单句，返回 wav 路径（命中缓存直接返回）。voice 为空则用当前保存音色。"""
        voice = clean_voice(voice) if voice else self.voice
        text = text.strip()
        if not text:
            raise ValueError("empty text")
        key_text = normalize_text(text) if self.normalize else text
        key = hashlib.sha1((self._sig(voice) + "|" + key_text).encode("utf-8")).hexdigest()
        path = os.path.join(self.cache_dir, key + ".wav")
        if os.path.exists(path):
            self._touch(path)
            return path
        self._load()
        with self._lock:
            if os.path.exists(path):
                self._touch(path)
                return path
            import numpy as np
            import scipy.io.wavfile

            wavs = self._chat.infer([key_text], skip_refine_text=True,
                                    params_infer_code=self._params(voice))
            wav = wavs[0]
            if wav.ndim == 2:
                wav = wav.T
            scipy.io.wavfile.write(path, SAMPLE_RATE, wav)
            self._evict()
        return path


# ================= 路由 =================
@app.get("/")
def index():
    with open(os.path.join(HERE, "index.html"), encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/html")


@app.get("/api/slides")
def api_slides():
    try:
        slides = extract_slides(CFG["pptx"])
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return jsonify({"pptx": CFG["pptx"], "slides": slides})


@app.get("/api/pptx")
def api_pptx_list():
    """当前 pptx、所在目录以及可切换的 pptx 文件列表。"""
    return jsonify({"current": CFG["pptx"], "dir": _pptx_dir(), "files": list_pptx()})


@app.post("/api/pptx")
def api_pptx_select():
    """切换当前 pptx（限定在当前 ppt 所在目录内）。body: {"name": "xxx.pptx"}"""
    data = request.get_json(force=True, silent=True) or {}
    name = os.path.basename(str(data.get("name", "")).strip())
    if not name or not name.lower().endswith(".pptx"):
        return jsonify({"ok": False, "error": "invalid name"}), 400
    path = os.path.join(_pptx_dir(), name)
    if not os.path.isfile(path):
        return jsonify({"ok": False, "error": f"not found: {name}"}), 404
    CFG["pptx"] = os.path.abspath(path)
    save_pptx_choice(CFG["pptx"])
    print(f"[serve] 切换 PPT -> {CFG['pptx']}", flush=True)
    return jsonify({"ok": True, "pptx": CFG["pptx"]})


@app.get("/api/text")
def api_text():
    try:
        slides = extract_slides(CFG["pptx"])
    except Exception as e:
        return Response(f"{type(e).__name__}: {e}", mimetype="text/plain"), 500
    out = []
    for s in slides:
        out.append(f"===== 第 {s['index']} 页 =====")
        body = [n["text"] for n in s["nodes"] if n["kind"] == "body"]
        notes = [n["text"] for n in s["nodes"] if n["kind"] == "notes"]
        out.extend(body)
        if notes:
            out.append("【备注】" + "\n".join(notes))
    return Response("\n".join(out), mimetype="text/plain")


@app.post("/api/slides/update")
def api_slides_update():
    """把编辑后的段落写回 pptx。body: {"updates":[{"slide":1,"id":"b:1:0","text":"..."}]}"""
    data = request.get_json(force=True, silent=True) or {}
    updates = data.get("updates") or []
    if not updates:
        return jsonify({"ok": False, "error": "no updates"}), 400
    try:
        n = apply_updates(CFG["pptx"], updates)
    except Exception as e:
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500
    return jsonify({"ok": True, "applied": n, "pptx": CFG["pptx"]})


@app.get("/api/normalize")
def api_normalize():
    """调试用：看某段文本规范化后的读法。"""
    return jsonify({"in": request.args.get("text", ""),
                    "out": normalize_text(request.args.get("text", ""))})


@app.get("/api/tts")
def api_tts():
    text = request.args.get("text", "")
    if not text.strip():
        return jsonify({"error": "empty text"}), 400
    try:
        path = CFG["engine"].synth(text)
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return send_file(path, mimetype="audio/wav")


@app.get("/api/prefetch")
def api_prefetch():
    """供前端预取上下句：只触发合成并写入缓存，不返回音频体。"""
    text = request.args.get("text", "")
    if not text.strip():
        return jsonify({"ok": False, "error": "empty text"}), 400
    try:
        path = CFG["engine"].synth(text)
    except Exception as e:
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500
    return jsonify({"ok": True, "cached": os.path.basename(path)})


@app.get("/api/cache")
def api_cache():
    return jsonify(CFG["engine"].cache_stats())


@app.get("/api/voice")
def api_voice_get():
    return jsonify(CFG["engine"].voice)


@app.post("/api/voice")
def api_voice_set():
    data = request.get_json(force=True, silent=True) or {}
    cfg = save_voice({**CFG["engine"].voice, **data})
    CFG["engine"].voice = cfg
    return jsonify(cfg)


@app.get("/api/voice/preview")
def api_voice_preview():
    """用查询参数临时合成试听，不改动已保存配置。"""
    cfg = dict(CFG["engine"].voice)
    for k in VOICE_DEFAULT:
        v = request.args.get(k)
        if v not in (None, ""):
            cfg[k] = v
    text = request.args.get("text") or "你好，我是智能语音助手。中文数字测试：百分之九十，提升了三点五个百分点。"
    try:
        path = CFG["engine"].synth(text, voice=cfg)
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return send_file(path, mimetype="audio/wav")


def main():
    ap = argparse.ArgumentParser(description="PPT 正文/备注 按需 TTS 服务")
    ap.add_argument("--pptx", default=None,
                    help="要提取文本的 pptx 路径（缺省：上次页面所选，否则内置默认）")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="ChatTTS 本地权重目录")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"), help="wav 缓存目录")
    ap.add_argument("--cache-max-mb", type=float, default=500,
                    help="语音缓存上限(MB)，超出按最久未用删除；0 表示不限制")
    ap.add_argument("--device", default="cuda", help="cuda / cpu")
    ap.add_argument("--compile", action="store_true", help="启用 torch.compile（首次较慢）")
    ap.add_argument("--no-normalize", action="store_true", help="关闭数字/符号的中文读法转换")
    ap.add_argument("--host", default="0.0.0.0", help="监听地址，0.0.0.0 允许远程访问")
    ap.add_argument("--port", type=int, default=8866)
    args = ap.parse_args()

    if args.pptx:
        pptx = args.pptx
    else:
        saved = load_pptx_choice()
        pptx = saved if saved and os.path.exists(saved) else DEFAULT_PPTX
    CFG["pptx"] = os.path.abspath(pptx)
    CFG["engine"] = TTSEngine(args.model, args.cache, device=args.device,
                              compile=args.compile, normalize=not args.no_normalize,
                              cache_max_mb=args.cache_max_mb)
    print(f"[serve] PPT : {CFG['pptx']}")
    print(f"[serve] 音色: {CFG['engine'].voice}")
    print(f"[serve] 缓存: 上限 {args.cache_max_mb:.0f} MB -> {os.path.abspath(args.cache)}")
    print("[serve] 正在加载模型…", flush=True)
    CFG["engine"].load()          # 启动即加载，首个请求无需等待
    print("[serve] 模型已就绪", flush=True)
    print(f"[serve] 监听: {args.host}:{args.port}", flush=True)
    print(f"[serve] 本机打开: http://localhost:{args.port}/")
    print(f"[serve] 远程访问: 确保放行端口后访问 http://<本机IP>:{args.port}/，"
          f"或从客户端做隧道 ssh -L {args.port}:127.0.0.1:{args.port} <用户>@<本机IP> "
          f"再打开 http://localhost:{args.port}/", flush=True)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
