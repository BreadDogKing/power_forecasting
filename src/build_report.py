"""把 report.md 渲染成自包含 HTML (图片以 base64 内嵌),
然后用浏览器打开, Ctrl+P 即可打印为 PDF.

用法:
    python src/build_report.py
    # 会生成 report/report.html 并自动用默认浏览器打开
"""

from __future__ import annotations

import base64
import re
import sys
import webbrowser
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "report" / "report.md"
HTML_PATH = ROOT / "report" / "report.html"
# 图片在项目根的 figures/, 不在 report/figures/
FIG_BASE_DIR = ROOT


def embed_images_as_base64(html: str, base_dir: Path) -> str:
    """把 html 中所有 <img src="figures/..."> 替换为 data URI (base64)."""

    def repl(m: re.Match) -> str:
        prefix, quote, rel_path, _ = m.group(1), m.group(2), m.group(3), m.group(2)
        p = base_dir / rel_path
        if not p.exists():
            print(f"[warn] 图片不存在: {p}")
            return m.group(0)
        suffix = p.suffix.lower().lstrip(".")
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif", "svg": "image/svg+xml"}.get(suffix, "application/octet-stream")
        with open(p, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        return f'{prefix}src={quote}data:{mime};base64,{data}{quote}'

    pattern = re.compile(r'(<img\s[^>]*?)src=(["\'])([^"\']+)\2')
    return pattern.sub(repl, html)


def replace_fig_placeholders(html: str, base_dir: Path) -> str:
    """把 markdown 渲染后产生的 <code>figures/xxx.png</code> 替换为真正的 <img>.

    report.md 中形如 '图N: 描述 — `figures/xx.png`' 经 markdown 渲染后是:
    <blockquote><p>图N: 描述 — <code>figures/xx.png</code></p></blockquote>
    直接在 HTML 上匹配 <code>figures/...</code> 即可.
    """
    pattern = re.compile(r'<code>(figures/[^\s<]+\.png)</code>')

    def repl(m: re.Match) -> str:
        path = m.group(1)
        full = base_dir / path
        if not full.exists():
            return m.group(0)
        return f'<figure><img src="{path}" alt="{path}"></figure>'

    return pattern.sub(repl, html)


CSS = """
<style>
@page { size: A4; margin: 18mm 16mm; }
body {
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", "Source Han Sans CN", sans-serif;
    line-height: 1.65;
    color: #222;
    max-width: 900px;
    margin: 0 auto;
    padding: 16px;
}
h1 { font-size: 26px; border-bottom: 2px solid #333; padding-bottom: 8px; margin-top: 0.5em; }
h2 { font-size: 20px; border-bottom: 1px solid #aaa; padding-bottom: 4px; margin-top: 1.6em; }
h3 { font-size: 16px; margin-top: 1.3em; color: #333; }
p, li { font-size: 13.5px; }
code {
    background: #f4f4f4; padding: 1px 5px; border-radius: 3px;
    font-family: "Consolas", "Monaco", monospace; font-size: 12.5px;
}
pre {
    background: #f6f8fa; padding: 10px 14px; border-radius: 5px;
    overflow-x: auto; font-size: 12px; line-height: 1.5;
}
pre code { background: transparent; padding: 0; }
blockquote {
    border-left: 4px solid #6c8ebf;
    background: #f5f8fc;
    margin: 8px 0;
    padding: 6px 14px;
    color: #444;
}
table {
    border-collapse: collapse; margin: 10px 0; width: 100%; font-size: 12.5px;
}
th, td { border: 1px solid #999; padding: 5px 9px; text-align: left; }
th { background: #eef2f7; font-weight: 600; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; padding: 4px; }
figure blockquote { display: inline-block; margin: 0 auto 6px; border: none; background: none; color: #555; font-size: 12px; }
hr { border: none; border-top: 1px solid #ccc; margin: 18px 0; }
a { color: #1976d2; word-break: break-all; }
</style>
"""


def main():
    if not MD_PATH.exists():
        sys.exit(f"找不到 {MD_PATH}")
    md_text = MD_PATH.read_text(encoding="utf-8")
    # 1. markdown -> html
    html_body = markdown.markdown(
        md_text,
        extensions=["extra", "tables", "sane_lists", "codehilite", "toc"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )
    # 2. 把 "图N: ... — figures/xx.png" 占位符替换为 <figure><img></figure>
    html_body = replace_fig_placeholders(html_body, FIG_BASE_DIR)
    # 3. 图片转 base64
    html_body = embed_images_as_base64(html_body, FIG_BASE_DIR)

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>家庭电力消耗预测 - 实验报告</title>
{CSS}
</head>
<body>
{html_body}
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"已生成: {HTML_PATH}")
    print(f"  大小: {HTML_PATH.stat().st_size / 1024:.1f} KB")
    # 自动打开浏览器
    try:
        webbrowser.open(HTML_PATH.resolve().as_uri())
        print("\n浏览器已自动打开. 在浏览器里按 Ctrl+P, 目标选 '另存为 PDF', 保存即可.")
    except Exception as e:
        print(f"(自动打开浏览器失败: {e}) 手动双击 {HTML_PATH}")


if __name__ == "__main__":
    main()
