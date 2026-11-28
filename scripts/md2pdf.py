"""md → pdf 변환 (manual.md, reserch.md 등).

사용:  py -3.14 scripts\\md2pdf.py manual.md [reserch_v0.2.md ...]
필요:  pip install markdown  (이 PC 에서는 Python 3.14 사용자 site 에 설치됨, .venv 에는 없음)
       Microsoft Edge (헤드리스 인쇄로 PDF 생성)
"""
import os
import subprocess
import sys
import tempfile

import markdown

EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
CSS = """
body { font-family: 'Malgun Gothic', '맑은 고딕', sans-serif; font-size: 10.5pt; line-height: 1.55; margin: 0 8mm; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 15pt; border-bottom: 1px solid #999; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 12.5pt; margin-top: 16px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 4px 6px; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, monospace; background: #f3f3f3; padding: 0 3px; }
pre { background: #f3f3f3; padding: 8px; white-space: pre-wrap; }
pre code { background: none; }
blockquote { border-left: 4px solid #999; margin: 8px 0; padding: 2px 10px; color: #444; }
@page { size: A4; margin: 15mm 10mm; }
"""


def convert(md_path: str) -> str:
    src = open(md_path, encoding="utf-8").read()
    body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    pdf = os.path.abspath(os.path.splitext(md_path)[0] + ".pdf")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fp:
        fp.write(html)
        tmp = fp.name
    edge = next(p for p in EDGE if os.path.exists(p))
    subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", "file:///" + tmp.replace("\\", "/")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    os.remove(tmp)
    return pdf


if __name__ == "__main__":
    for a in sys.argv[1:] or ["manual.md"]:
        print(convert(a), os.path.getsize(os.path.splitext(a)[0] + ".pdf"), "bytes")
