"""
tools/pdf_convert.py
====================
Dify 插件核心工具：通过远程 PaddleOCR-VL-1.5 Gradio 服务把扫描版 PDF 转为 Markdown。

gradio_client 版本兼容说明
--------------------------
- 0.16.x：无 handle_file，直接传本地路径字符串，客户端自动上传
- 1.0+  ：引入 handle_file(path)，需要显式包装

本模块通过 _make_file_arg() 在运行时自动检测版本并选择正确的传参方式，
无论实际安装的是哪个版本都能正常工作。
"""

import base64
import io
import re
import ssl
import tempfile
import urllib.request
from collections.abc import Generator
from io import BytesIO
from typing import Any

import certifi
import fitz  # PyMuPDF
from PIL import Image
from gradio_client import Client

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

# 默认远程服务地址（可被 service_url 参数覆盖）
DEFAULT_URL = ""  # 请在插件配置中填写你的 OCR 服务地址


# ---------------------------------------------------------------------------
# gradio_client 版本兼容：自动选择文件传参方式
# ---------------------------------------------------------------------------

def _make_file_arg(local_path: str):
    """
    兼容 gradio_client 0.16.x 和 1.0+ 的文件参数构造。

    - 0.16.x 没有 handle_file，predict() 直接接受本地路径字符串，
      FileSerializable 会自动将其序列化为 base64 上传。
    - 1.0+ 引入 handle_file()，需要显式包装才能被识别为文件。

    通过运行时 import 检测，避免硬编码版本号。
    """
    try:
        from gradio_client import handle_file  # 1.0+
        return handle_file(local_path)
    except ImportError:
        return local_path  # 0.16.x：直接传路径字符串


# ---------------------------------------------------------------------------
# SSL 双模式下载
# ---------------------------------------------------------------------------

def _download(url: str) -> BytesIO:
    """
    下载文件到内存，兼容两种场景：
    场景 A：公网/有效证书 URL → 使用 certifi CA 证书验证
    场景 B：Dify 内部文件 URL（自签名证书）→ 跳过证书验证

    ARM64 离线容器系统 CA 为空，ssl.create_default_context() 在
    创建阶段即崩溃，CERT_NONE 根本不会生效，必须用 certifi.where()。
    Dify 内部 URL 使用自签名证书，certifi 无法验证，必须 CERT_NONE。
    """
    is_dify_internal = any(x in url for x in [
        "/files/", "/console/api/", "127.0.0.1", "localhost", "dify"
    ])
    if is_dify_internal:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    else:
        ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
        return BytesIO(resp.read())


# ---------------------------------------------------------------------------
# 页码范围解析
# ---------------------------------------------------------------------------

def parse_page_range(page_range: str, total: int) -> list[int]:
    """
    解析页码范围字符串，返回 0-indexed 页码列表（去重并升序排列）。

    格式：
      ""          → 全部页面
      "1-5"       → 第 1~5 页（含首尾）
      "3-"        → 第 3 页到末尾
      "2,4,6"     → 离散页码
      "1-3,5,7-9" → 混合格式
    """
    s = (page_range or "").strip()
    if not s:
        return list(range(total))

    indices: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s.strip()) if lo_s.strip() else 1
            hi = int(hi_s.strip()) if hi_s.strip() else total
            for p in range(lo, hi + 1):
                if 1 <= p <= total:
                    indices.add(p - 1)
        elif part:
            p = int(part)
            if 1 <= p <= total:
                indices.add(p - 1)

    return sorted(indices)


# ---------------------------------------------------------------------------
# PDF 页面渲染
# ---------------------------------------------------------------------------

def render_page(page: fitz.Page, dpi: int) -> Image.Image:
    """将 fitz.Page 渲染为 PIL RGB Image。"""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def image_to_base64_uri(img: Image.Image) -> str:
    """将 PIL Image 编码为 PNG base64 data-URI，可直接嵌入 Markdown。"""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# OCR 调用
# ---------------------------------------------------------------------------

def parse_page_ocr(client: Client, img_path: str,
                   orient: bool, unwarp: bool, layout: bool,
                   timeout: int = 300, retries: int = 2) -> str:
    """
    调用远程 Gradio /parse_document，返回该页 Markdown 字符串。

    - timeout：单次 predict 等待上限（秒），默认 300 秒
    - retries：超时/失败后的重试次数，默认 2（共最多 3 次调用）
    每次重试前退避 3s * attempt，避免服务端积压。
    """
    import time
    last_exc: Exception = RuntimeError("未知错误")
    for attempt in range(1, retries + 2):       # 1, 2, 3
        try:
            job = client.submit(
                image=_make_file_arg(img_path),
                use_orientation=orient,
                use_unwarping=unwarp,
                use_layout=layout,
                api_name="/parse_document",
            )
            result = job.result(timeout=timeout)
            if isinstance(result, (list, tuple)):
                md = result[2] if len(result) > 2 and result[2] else result[0]
                return md if isinstance(md, str) else str(md)
            return str(result)
        except Exception as e:
            last_exc = e
            if attempt <= retries:
                time.sleep(3 * attempt)         # 退避：3s、6s
    raise last_exc


# ---------------------------------------------------------------------------
# Markdown 清洗
# ---------------------------------------------------------------------------

def html_tables_to_md(md: str) -> str:
    """
    将所有 HTML 表格转换为 Markdown 表格。
    含 colspan/rowspan 的复杂表「拍平」：忽略合并，文字完整保留。
    自动去除全空行/全空列，单列退化为纯文本行。
    """
    def convert(match: re.Match) -> str:
        table = match.group(0)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S)
        if not rows:
            return ""
        grid = []
        for row in rows:
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S)
            cells = [re.sub(r"<[^>]+>", "", c).replace("\n", " ").strip() for c in cells]
            grid.append(cells)
        if not grid:
            return ""
        ncol = max(len(r) for r in grid)
        grid = [r + [""] * (ncol - len(r)) for r in grid]
        grid = [r for r in grid if any(c for c in r)]
        if not grid:
            return ""
        keep = [j for j in range(ncol) if any(grid[i][j] for i in range(len(grid)))]
        grid = [[r[j] for j in keep] for r in grid]
        ncol = len(keep)
        if ncol == 0:
            return ""
        if ncol == 1:
            return "\n".join(r[0] for r in grid)
        lines = [
            "| " + " | ".join(grid[0]) + " |",
            "| " + " | ".join(["---"] * ncol) + " |",
        ]
        for r in grid[1:]:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    return re.sub(r"<table.*?</table>", convert, md, flags=re.S)


def clean_markdown(md: str) -> str:
    """
    清洗 OCR 输出的 Markdown：
    1. 去除 LaTeX 噪声（\\text{}、\\underline{}、$...$）
    2. 去除服务器本地断链图片引用（imgs/...）
    3. HTML 表格 → Markdown 表格
    4. 去除排版标签 div/span/center/p（保留内容文字）
    """
    md = re.sub(r"\\text\{([^{}]*)\}", r"\1", md)
    md = re.sub(r"\\underline\{([^{}]*)\}", r"\1", md)
    md = re.sub(r"\$\s*([^$]*?)\s*\$", r"\1", md)
    md = md.replace("$", "")
    md = re.sub(r'<div[^>]*>\s*<img[^>]*src="imgs/[^"]*"[^>]*/?>\s*</div>', "", md)
    md = re.sub(r'<img[^>]*src="imgs/[^"]*"[^>]*/?>', "", md)
    md = html_tables_to_md(md)
    md = re.sub(r"</?(div|span|center|p)[^>]*>", "", md)
    return md.strip()


# ---------------------------------------------------------------------------
# Dify 工具类
# ---------------------------------------------------------------------------

class PdfConvertTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        # ── 参数提取 ──────────────────────────────────────────────────────────
        file_meta = tool_parameters.get("file")
        # 过滤所有无效值：空字符串、纯斜杠、空白，均回落到 DEFAULT_URL
        _raw_url = str(tool_parameters.get("service_url") or "").strip().rstrip("/").strip()
        service_url = _raw_url if _raw_url.startswith("http") else DEFAULT_URL
        dpi = int(tool_parameters.get("dpi") or 300)
        orient = bool(tool_parameters.get("use_orient", False))
        unwarp = bool(tool_parameters.get("use_unwarp", False))
        layout = bool(tool_parameters.get("use_layout", True))
        embed_images = bool(tool_parameters.get("embed_images", False))
        page_range_str = (tool_parameters.get("page_range") or "").strip()

        if not file_meta:
            raise Exception("未收到 PDF 文件，请检查参数配置。")

        try:
            # ── 下载 PDF ──────────────────────────────────────────────────────
            yield self.create_text_message("⬇️ 正在下载 PDF 文件...")
            pdf_bytes = _download(file_meta.url)

            # ── 打开 PDF，解析页码范围 ────────────────────────────────────────
            pdf_bytes.seek(0)
            doc = fitz.open(stream=pdf_bytes.read(), filetype="pdf")
            total_pages = doc.page_count
            page_indices = parse_page_range(page_range_str, total_pages)

            if not page_indices:
                raise Exception(
                    f"页码范围 '{page_range_str}' 未匹配到任何页面（共 {total_pages} 页）。"
                )

            # 检测 gradio_client 版本，记录到进度信息
            try:
                import gradio_client as _gc
                gc_ver = getattr(_gc, "__version__", "unknown")
            except Exception:
                gc_ver = "unknown"

            yield self.create_text_message(
                f"📄 PDF 共 {total_pages} 页，本次处理第 {[i + 1 for i in page_indices]} 页\n"
                f"🔗 OCR 服务：{service_url}\n"
                f"⚙️ DPI：{dpi} | 方向校正：{'是' if orient else '否'} | "
                f"去扭曲：{'是' if unwarp else '否'} | 图表解析：{'是' if layout else '否'} | "
                f"嵌入原图：{'是（base64）' if embed_images else '否'}\n"
                f"📦 gradio_client 版本：{gc_ver}"
            )

            # ── 连接远程 OCR 服务 ─────────────────────────────────────────────
            yield self.create_text_message("🔌 正在连接远程 OCR 服务...")
            client = Client(service_url)

            # ── 逐页渲染 + OCR + 拼接 ─────────────────────────────────────────
            md_parts: list[str] = [
                f"# PDF 转 Markdown\n\n"
                f"> 处理页数：{len(page_indices)} 页｜DPI：{dpi}｜"
                f"方向校正：{'是' if orient else '否'}｜"
                f"去扭曲：{'是' if unwarp else '否'}｜"
                f"图表解析：{'是' if layout else '否'}\n"
            ]

            success_count = 0
            skip_count = 0

            with tempfile.TemporaryDirectory() as tmp_dir:
                for idx, page_i in enumerate(page_indices):
                    page_num = page_i + 1
                    yield self.create_text_message(
                        f"🔍 解析第 {page_num} 页（{idx + 1}/{len(page_indices)}）..."
                    )

                    img = None
                    try:
                        page = doc[page_i]
                        img = render_page(page, dpi)

                        tmp_img_path = f"{tmp_dir}/page_{page_num:03d}.png"
                        img.save(tmp_img_path)

                        page_md = clean_markdown(
                            parse_page_ocr(
                                client, tmp_img_path, orient, unwarp, layout,
                                timeout=300, retries=2,
                            )
                        )
                    except Exception as e:
                        page_md = f"*（第 {page_num} 页解析失败：{e}）*"

                    if not page_md.strip():
                        skip_count += 1
                        continue

                    md_parts.append(f"\n---\n\n## 第 {page_num} 页\n")

                    if embed_images and img is not None:
                        b64_uri = image_to_base64_uri(img)
                        md_parts.append(f"\n![第 {page_num} 页原图]({b64_uri})\n")

                    md_parts.append("\n" + page_md + "\n")
                    success_count += 1

            doc.close()

            md_parts.append(
                f"\n---\n\n## 转换完成\n\n"
                f"- ✅ 成功解析：{success_count} 页\n"
                f"- ⏭️ 跳过空白页：{skip_count} 页\n"
                f"- 🖼️ 图片嵌入：{'是（base64 内联）' if embed_images else '否（纯文本模式）'}\n\n"
                f"> ⚠️ 表格与印章已尽量还原，手写签名请人工核对。\n"
            )

            final_md = "".join(md_parts)

            yield self.create_text_message(
                f"✅ 转换完成！成功 {success_count} 页，跳过空白页 {skip_count} 页。"
            )
            yield self.create_text_message(final_md)

        except Exception as e:
            raise Exception(f"PDF 转 Markdown 失败：{str(e)}")
