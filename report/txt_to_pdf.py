#!/usr/bin/env python3
"""
TXT 转 PDF 工具
手动选择 txt 文件，自动生成同名 PDF。
依赖: pip install reportlab
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


# ── 字体注册（支持中文） ───────────────────────────────────────────────────────
def _register_chinese_font():
    """尝试注册系统中文字体，返回可用字体名。"""
    candidates = [
        # Windows
        ("SimSun",   r"C:\Windows\Fonts\simsun.ttc"),
        ("SimHei",   r"C:\Windows\Fonts\simhei.ttf"),
        ("MsYaHei",  r"C:\Windows\Fonts\msyh.ttc"),
        ("MsYaHei",  r"C:\Windows\Fonts\msyh.ttf"),
        # macOS
        ("PingFang", "/System/Library/Fonts/PingFang.ttc"),
        # Linux
        ("WenQuanYi", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    for name, path in candidates:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                return name
            except Exception:
                continue
    return None  # 回退到默认字体（可能乱码）


# ── 核心转换 ───────────────────────────────────────────────────────────────────
def txt_to_pdf(txt_path: str, font_name: str | None, font_size: int = 11) -> str:
    """将 txt_path 转换为同目录同名 PDF，返回 PDF 路径。"""
    pdf_path = os.path.splitext(txt_path)[0] + ".pdf"

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    # 样式
    base_font = font_name if font_name else "Helvetica"
    style = ParagraphStyle(
        "body",
        fontName=base_font,
        fontSize=font_size,
        leading=font_size * 1.6,
        wordWrap="CJK",
    )

    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    story = []
    for raw_line in lines:
        text = raw_line.rstrip("\n").rstrip("\r")
        # 转义 reportlab 特殊字符
        text = (
            text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
        )
        if text.strip() == "":
            story.append(Spacer(1, font_size * 0.6))
        else:
            story.append(Paragraph(text, style))

    doc.build(story)
    return pdf_path


# ── GUI 主流程 ─────────────────────────────────────────────────────────────────
def main():
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口

    # 字体注册
    font_name = _register_chinese_font()

    # 选择文件（可多选）
    files = filedialog.askopenfilenames(
        title="选择要转换的 TXT 文件（可多选）",
        filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")],
    )

    if not files:
        messagebox.showinfo("提示", "未选择任何文件，退出。")
        return

    successes = []
    failures = []

    for txt_path in files:
        try:
            pdf_path = txt_to_pdf(txt_path, font_name)
            successes.append(pdf_path)
        except Exception as e:
            failures.append(f"{os.path.basename(txt_path)}: {e}")

    # 结果提示
    msg_parts = []
    if successes:
        msg_parts.append(f"✅ 成功 {len(successes)} 个：\n" + "\n".join(successes))
    if failures:
        msg_parts.append(f"❌ 失败 {len(failures)} 个：\n" + "\n".join(failures))

    messagebox.showinfo("转换完成", "\n\n".join(msg_parts))
    root.destroy()


if __name__ == "__main__":
    main()
