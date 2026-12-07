import os
import re

plan_path = r"C:\Users\VICTUS\.gemini\antigravity\brain\8d512d9b-8159-4e8b-9afe-3edb32120533\execution_plan.md"
out_html_path = r"c:\Users\VICTUS\Desktop\minnor project\G2P2C\report\execution_plan.html"

with open(plan_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

html_out = []
in_table = False
in_code = False
in_list = False

def escape_html(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

for line in lines:
    line_str = line.rstrip("\r\n")

    if line_str.startswith("```"):
        if in_code:
            html_out.append("</code></pre>")
            in_code = False
        else:
            if in_list:
                html_out.append("</ul>" if in_list != "ol" else "</ol>")
                in_list = False
            html_out.append("<pre><code>")
            in_code = True
        continue
    if in_code:
        html_out.append(escape_html(line_str) + "\n")
        continue

    if "|" in line_str and line_str.strip().startswith("|") and line_str.strip().endswith("|"):
        parts = [p.strip() for p in line_str.strip().strip("|").split("|")]
        if all(re.match(r"^:?-+:?$", p) for p in parts if p):
            continue
        if not in_table:
            if in_list:
                html_out.append("</ul>" if in_list != "ol" else "</ol>")
                in_list = False
            html_out.append("<table>")
            in_table = True
            html_out.append("<thead><tr>" + "".join(f"<th>{escape_html(p)}</th>" for p in parts) + "</tr></thead><tbody>")
        else:
            html_out.append("<tr>" + "".join(f"<td>{escape_html(p)}</td>" for p in parts) + "</tr>")
        continue
    else:
        if in_table:
            html_out.append("</tbody></table>")
            in_table = False

    if line_str.startswith(">"):
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        alert_content = line_str.lstrip("> ").strip()
        alert_class = "callout"
        if "[!IMPORTANT]" in alert_content:
            alert_class += " callout-important"
            alert_content = alert_content.replace("[!IMPORTANT]", "<strong>IMPORTANT:</strong>")
        elif "[!NOTE]" in alert_content:
            alert_class += " callout-note"
            alert_content = alert_content.replace("[!NOTE]", "<strong>NOTE:</strong>")
        elif "[!WARNING]" in alert_content:
            alert_class += " callout-warning"
            alert_content = alert_content.replace("[!WARNING]", "<strong>WARNING:</strong>")
        elif "[!CAUTION]" in alert_content:
            alert_class += " callout-caution"
            alert_content = alert_content.replace("[!CAUTION]", "<strong>CAUTION:</strong>")
        html_out.append(f'<div class="{alert_class}">{alert_content}</div>')
        continue

    if line_str.strip() == "---":
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        html_out.append("<hr>")
        continue

    if line_str.startswith("# "):
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        html_out.append(f"<h1>{escape_html(line_str[2:].strip())}</h1>")
        continue
    if line_str.startswith("## "):
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        html_out.append(f"<h2>{escape_html(line_str[3:].strip())}</h2>")
        continue
    if line_str.startswith("### "):
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        html_out.append(f"<h3>{escape_html(line_str[4:].strip())}</h3>")
        continue
    if line_str.startswith("#### "):
        if in_list:
            html_out.append("</ul>" if in_list != "ol" else "</ol>")
            in_list = False
        html_out.append(f"<h4>{escape_html(line_str[5:].strip())}</h4>")
        continue

    list_match = re.match(r"^[-*]\s+(.*)$", line_str)
    if list_match:
        if not in_list:
            html_out.append("<ul>")
            in_list = True
        item_text = list_match.group(1)
        item_text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", item_text)
        item_text = re.sub(r"`(.*?)`", r"<code>\1</code>", item_text)
        html_out.append(f"<li>{item_text}</li>")
        continue
    else:
        num_list_match = re.match(r"^\d+\.\s+(.*)$", line_str)
        if num_list_match:
            if not in_list:
                html_out.append("<ol>")
                in_list = "ol"
            item_text = num_list_match.group(1)
            item_text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", item_text)
            item_text = re.sub(r"`(.*?)`", r"<code>\1</code>", item_text)
            html_out.append(f"<li>{item_text}</li>")
            continue
        elif in_list:
            html_out.append("</ol>" if in_list == "ol" else "</ul>")
            in_list = False

    if not line_str.strip():
        continue

    para = line_str
    para = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", para)
    para = re.sub(r"`(.*?)`", r"<code>\1</code>", para)
    html_out.append(f"<p>{para}</p>")

if in_table:
    html_out.append("</tbody></table>")
if in_list:
    html_out.append("</ol>" if in_list == "ol" else "</ul>")

full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Minor Project Execution Plan - G2P2C</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 14mm 18mm 14mm;
  }}
  body {{
    font-family: 'Segoe UI', Helvetica, Arial, sans-serif;
    color: #1a1a1a;
    line-height: 1.5;
    font-size: 13px;
  }}
  h1 {{
    color: #0b3c5d;
    font-size: 21px;
    border-bottom: 2px solid #0b3c5d;
    padding-bottom: 5px;
    margin-top: 0;
  }}
  h2 {{
    color: #1d2731;
    font-size: 16px;
    border-bottom: 1px solid #ddd;
    padding-bottom: 3px;
    margin-top: 20px;
    page-break-after: avoid;
  }}
  h3 {{
    color: #328cc1;
    font-size: 14.5px;
    margin-top: 14px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  h4 {{
    color: #444;
    font-size: 13px;
    margin-top: 10px;
    margin-bottom: 3px;
    page-break-after: avoid;
  }}
  p {{
    margin: 5px 0;
  }}
  ul, ol {{
    margin: 5px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0;
    font-size: 11.5px;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #c0c0c0;
    padding: 5px 8px;
    text-align: left;
  }}
  th {{
    background-color: #f0f4f8;
    color: #0b3c5d;
    font-weight: 600;
  }}
  tr:nth-child(even) {{
    background-color: #fafbfc;
  }}
  code {{
    background-color: #f3f3f3;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 11px;
  }}
  pre {{
    background-color: #f7f9fa;
    border: 1px solid #e1e4e8;
    border-radius: 4px;
    padding: 8px;
    font-family: Consolas, monospace;
    font-size: 10.5px;
    overflow-x: auto;
    page-break-inside: avoid;
  }}
  .callout {{
    border-left: 4px solid #328cc1;
    background-color: #f0f7fb;
    padding: 7px 11px;
    margin: 8px 0;
    border-radius: 0 4px 4px 0;
    font-size: 12px;
    page-break-inside: avoid;
  }}
  .callout-important {{
    border-left-color: #d9534f;
    background-color: #fdf7f7;
  }}
  .callout-warning {{
    border-left-color: #f0ad4e;
    background-color: #fcf8f2;
  }}
  .callout-note {{
    border-left-color: #0275d8;
    background-color: #f4f8fb;
  }}
  .callout-caution {{
    border-left-color: #d9534f;
    background-color: #fff2f2;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e0e0e0;
    margin: 14px 0;
  }}
</style>
</head>
<body>
""" + "\n".join(html_out) + """
</body>
</html>"""

with open(out_html_path, "w", encoding="utf-8") as f:
    f.write(full_html)
print("Saved HTML to:", out_html_path)
