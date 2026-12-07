import os
import re
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Clean emojis that might cause warnings
def strip_unsupported_chars(s):
    # Remove emoji / surrogate blocks
    return re.sub(r'[\U00010000-\U0010ffff]', '', s)

plan_path = r"C:\Users\VICTUS\.gemini\antigravity\brain\8d512d9b-8159-4e8b-9afe-3edb32120533\execution_plan.md"
pdf_path = r"c:\Users\VICTUS\Desktop\minnor project\G2P2C\report\execution_plan.pdf"

with open(plan_path, "r", encoding="utf-8") as f:
    text = f.read()

text = strip_unsupported_chars(text)
lines = text.splitlines()

# Setup style
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'

PAGE_WIDTH = 8.27
PAGE_HEIGHT = 11.69
LEFT_MARGIN = 0.7
RIGHT_MARGIN = 7.57
TOP_MARGIN = 11.0
BOTTOM_MARGIN = 0.8
USABLE_WIDTH = RIGHT_MARGIN - LEFT_MARGIN

class DocumentRenderer:
    def __init__(self, pdf_file):
        self.pdf = PdfPages(pdf_file)
        self.page_num = 0
        self.fig = None
        self.ax = None
        self.cur_y = TOP_MARGIN
        self.new_page()

    def new_page(self):
        if self.fig is not None:
            self.ax.text(PAGE_WIDTH / 2.0, BOTTOM_MARGIN / 2.0, f"- Page {self.page_num} -",
                         ha='center', va='center', fontsize=9, color='#666666')
            self.pdf.savefig(self.fig)
            plt.close(self.fig)

        self.page_num += 1
        self.fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT), dpi=150)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.cur_y = TOP_MARGIN

        if self.page_num > 1:
            self.ax.text(LEFT_MARGIN, TOP_MARGIN + 0.3, "G2P2C Minor Project Report — Execution Plan",
                         ha='left', va='center', fontsize=8.5, color='#777777', style='italic')
            self.ax.plot([LEFT_MARGIN, RIGHT_MARGIN], [TOP_MARGIN + 0.2, TOP_MARGIN + 0.2],
                         color='#cccccc', lw=0.75)

    def check_space(self, needed_height):
        if self.cur_y - needed_height < BOTTOM_MARGIN:
            self.new_page()

    def draw_h1(self, text):
        self.check_space(0.8)
        self.ax.text(LEFT_MARGIN, self.cur_y, text, fontsize=15.5, fontweight='bold', color='#0b3c5d', va='top')
        self.cur_y -= 0.35
        self.ax.plot([LEFT_MARGIN, RIGHT_MARGIN], [self.cur_y, self.cur_y], color='#0b3c5d', lw=1.8)
        self.cur_y -= 0.25

    def draw_h2(self, text):
        self.check_space(0.65)
        self.cur_y -= 0.12
        self.ax.text(LEFT_MARGIN, self.cur_y, text, fontsize=12.5, fontweight='bold', color='#1d2731', va='top')
        self.cur_y -= 0.28
        self.ax.plot([LEFT_MARGIN, RIGHT_MARGIN], [self.cur_y, self.cur_y], color='#d0d7de', lw=1.0)
        self.cur_y -= 0.18

    def draw_h3(self, text):
        self.check_space(0.5)
        self.cur_y -= 0.08
        self.ax.text(LEFT_MARGIN, self.cur_y, text, fontsize=11, fontweight='bold', color='#328cc1', va='top')
        self.cur_y -= 0.24

    def draw_h4(self, text):
        self.check_space(0.4)
        self.ax.text(LEFT_MARGIN, self.cur_y, text, fontsize=10, fontweight='bold', color='#444444', va='top')
        self.cur_y -= 0.2

    def draw_paragraph(self, text, indent=0.0, italic=False, color='#222222'):
        import textwrap
        chars_per_line = int((USABLE_WIDTH - indent) * 13.5)
        lines = textwrap.wrap(text, width=chars_per_line) if text else [""]
        needed = len(lines) * 0.17 + 0.08
        self.check_space(needed)

        for line in lines:
            style = 'italic' if italic else 'normal'
            self.ax.text(LEFT_MARGIN + indent, self.cur_y, line, fontsize=9.2, color=color,
                         style=style, va='top')
            self.cur_y -= 0.17
        self.cur_y -= 0.05

    def draw_callout(self, alert_type, text):
        import textwrap
        chars_per_line = int((USABLE_WIDTH - 0.5) * 13.5)
        wrapped = textwrap.wrap(text, width=chars_per_line)
        box_height = len(wrapped) * 0.17 + 0.20
        self.check_space(box_height + 0.1)

        border_colors = {
            'IMPORTANT': '#d9534f',
            'WARNING': '#f0ad4e',
            'NOTE': '#0275d8',
            'CAUTION': '#d9534f'
        }
        bg_colors = {
            'IMPORTANT': '#fdf7f7',
            'WARNING': '#fcf8f2',
            'NOTE': '#f4f8fb',
            'CAUTION': '#fff2f2'
        }
        bcolor = border_colors.get(alert_type, '#328cc1')
        bgcolor = bg_colors.get(alert_type, '#f0f7fb')

        rect = plt.Rectangle((LEFT_MARGIN, self.cur_y - box_height), USABLE_WIDTH, box_height,
                             facecolor=bgcolor, edgecolor='none')
        self.ax.add_patch(rect)
        stripe = plt.Rectangle((LEFT_MARGIN, self.cur_y - box_height), 0.08, box_height,
                               facecolor=bcolor, edgecolor='none')
        self.ax.add_patch(stripe)

        text_y = self.cur_y - 0.1
        self.ax.text(LEFT_MARGIN + 0.18, text_y, f"{alert_type}:", fontsize=9.2, fontweight='bold',
                     color=bcolor, va='top')
        text_y -= 0.17
        for line in wrapped:
            self.ax.text(LEFT_MARGIN + 0.18, text_y, line, fontsize=8.8, color='#333333', va='top')
            text_y -= 0.17

        self.cur_y -= (box_height + 0.12)

    def draw_table(self, headers, rows):
        num_cols = len(headers)
        if num_cols == 0:
            return

        col_w = USABLE_WIDTH / num_cols
        row_height = 0.28
        total_height = (len(rows) + 1) * row_height + 0.1
        self.check_space(min(total_height, 1.2))

        header_y = self.cur_y
        h_rect = plt.Rectangle((LEFT_MARGIN, header_y - row_height), USABLE_WIDTH, row_height,
                               facecolor='#f0f4f8', edgecolor='#c0c0c0', lw=0.6)
        self.ax.add_patch(h_rect)

        for col_idx, h_text in enumerate(headers):
            self.ax.text(LEFT_MARGIN + col_idx * col_w + 0.05, header_y - 0.08, h_text,
                         fontsize=8.5, fontweight='bold', color='#0b3c5d', va='top')

        self.cur_y -= row_height

        for r_idx, row in enumerate(rows):
            self.check_space(row_height + 0.05)
            y = self.cur_y
            bg = '#fafbfc' if r_idx % 2 == 1 else '#ffffff'
            r_rect = plt.Rectangle((LEFT_MARGIN, y - row_height), USABLE_WIDTH, row_height,
                                   facecolor=bg, edgecolor='#dddddd', lw=0.5)
            self.ax.add_patch(r_rect)

            for col_idx, cell in enumerate(row[:num_cols]):
                c_text = cell.replace('**', '').replace('`', '')
                max_chars = int(col_w * 13)
                if len(c_text) > max_chars:
                    c_text = c_text[:max_chars - 3] + '...'
                self.ax.text(LEFT_MARGIN + col_idx * col_w + 0.05, y - 0.08, c_text,
                             fontsize=8.0, color='#222222', va='top')
            self.cur_y -= row_height

        self.cur_y -= 0.12

    def draw_code_block(self, code_text):
        lines = code_text.strip().splitlines()
        box_height = len(lines) * 0.16 + 0.16
        self.check_space(box_height + 0.08)

        rect = plt.Rectangle((LEFT_MARGIN, self.cur_y - box_height), USABLE_WIDTH, box_height,
                             facecolor='#f7f9fa', edgecolor='#d0d7de', lw=0.7)
        self.ax.add_patch(rect)

        c_y = self.cur_y - 0.09
        for line in lines:
            self.ax.text(LEFT_MARGIN + 0.15, c_y, line, fontsize=8.0, fontfamily='monospace',
                         color='#24292f', va='top')
            c_y -= 0.16

        self.cur_y -= (box_height + 0.12)

    def draw_hr(self):
        self.check_space(0.2)
        self.cur_y -= 0.05
        self.ax.plot([LEFT_MARGIN, RIGHT_MARGIN], [self.cur_y, self.cur_y], color='#e1e4e8', lw=0.75)
        self.cur_y -= 0.12

    def finish(self):
        if self.fig is not None:
            self.ax.text(PAGE_WIDTH / 2.0, BOTTOM_MARGIN / 2.0, f"- Page {self.page_num} -",
                         ha='center', va='center', fontsize=9, color='#666666')
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.pdf.close()

renderer = DocumentRenderer(pdf_path)

i = 0
while i < len(lines):
    line = lines[i].rstrip()

    if not line:
        i += 1
        continue

    if line.startswith("```"):
        code_lines = []
        i += 1
        while i < len(lines) and not lines[i].strip().startswith("```"):
            code_lines.append(lines[i])
            i += 1
        i += 1
        renderer.draw_code_block("\n".join(code_lines))
        continue

    if "|" in line and line.strip().startswith("|") and line.strip().endswith("|"):
        table_lines = []
        while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
            table_lines.append(lines[i].strip())
            i += 1
        
        headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
        data_rows = []
        for r_line in table_lines[1:]:
            cells = [c.strip() for c in r_line.strip("|").split("|")]
            if all(re.match(r"^:?-+:?$", c) for c in cells if c):
                continue
            data_rows.append(cells)
        renderer.draw_table(headers, data_rows)
        continue

    if line.startswith(">"):
        callout_lines = []
        while i < len(lines) and lines[i].startswith(">"):
            c_text = lines[i].lstrip("> ").strip()
            callout_lines.append(c_text)
            i += 1
        full_callout = " ".join(callout_lines)
        alert_type = 'NOTE'
        for atype in ['IMPORTANT', 'WARNING', 'NOTE', 'CAUTION']:
            if f"[!{atype}]" in full_callout:
                alert_type = atype
                full_callout = full_callout.replace(f"[!{atype}]", "").strip()
                break
        renderer.draw_callout(alert_type, full_callout)
        continue

    if line.startswith("# "):
        renderer.draw_h1(line[2:].strip())
        i += 1
        continue
    if line.startswith("## "):
        renderer.draw_h2(line[3:].strip())
        i += 1
        continue
    if line.startswith("### "):
        renderer.draw_h3(line[4:].strip())
        i += 1
        continue
    if line.startswith("#### "):
        renderer.draw_h4(line[5:].strip())
        i += 1
        continue

    if line.strip() == "---":
        renderer.draw_hr()
        i += 1
        continue

    list_match = re.match(r"^[-*]\s+(.*)$", line)
    if list_match:
        item_text = list_match.group(1).replace("**", "")
        renderer.draw_paragraph("•  " + item_text, indent=0.18)
        i += 1
        continue

    num_match = re.match(r"^(\d+)\.\s+(.*)$", line)
    if num_match:
        num = num_match.group(1)
        item_text = num_match.group(2).replace("**", "")
        renderer.draw_paragraph(f"{num}.  {item_text}", indent=0.18)
        i += 1
        continue

    p_text = line.replace("**", "").replace("`", "")
    renderer.draw_paragraph(p_text)
    i += 1

renderer.finish()
print("Clean execution_plan.pdf successfully regenerated!")
