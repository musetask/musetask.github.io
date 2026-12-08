#!/usr/bin/env python3
"""按 std.html 的排版规范做无损格式修正：

1. 给 <img> 补固有 width/height（读 PNG/SVG 文件头），减少布局抖动；
2. 给 <th> 补 scope="col" / scope="row"（首行全为表头 → col，行首 th → row）。

用法：
    python3 tools/htmlfmt.py --check [路径...]   # 只报告
    python3 tools/htmlfmt.py --write [路径...]   # 就地修改
不传路径时处理仓库内全部 .html（跳过 _src/、node_modules/、.git/）。

作为模块：
    from htmlfmt import normalize
    html = normalize(html, base_dir)
"""
import os
import re
import sys
from urllib.parse import unquote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {'.git', '.playwright-mcp', 'node_modules', '_src'}

IMG_RE = re.compile(r'<img\b[^>]*?>', re.I)
TAG_RE = re.compile(r'<(/?)([a-zA-Z][\w:-]*)([^>]*?)(/?)>')
ATTR_RE = re.compile(r'([\w:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))')


def _attrs(tag_body):
    out = {}
    for m in ATTR_RE.finditer(tag_body):
        out[m.group(1).lower()] = next((g for g in m.groups()[1:] if g is not None), '')
    return out


def png_size(path):
    with open(path, 'rb') as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b'\x89PNG\r\n\x1a\n':
        return None
    return int.from_bytes(head[16:20], 'big'), int.from_bytes(head[20:24], 'big')


def svg_size(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read(4096)
    def num(v):
        m = re.match(r'^\s*([\d.]+)', v or '')
        return float(m.group(1)) if m else None
    wm = re.search(r'\bwidth\s*=\s*["\']([^"\']+)', text, re.I)
    hm = re.search(r'\bheight\s*=\s*["\']([^"\']+)', text, re.I)
    w, h = num(wm.group(1)) if wm else None, num(hm.group(1)) if hm else None
    if not (w and h):
        vm = re.search(r'\bviewBox\s*=\s*["\']([^"\']+)', text, re.I)
        if vm:
            parts = re.split(r'[\s,]+', vm.group(1).strip())
            if len(parts) == 4:
                w, h = float(parts[2]), float(parts[3])
    if not (w and h):
        return None
    return int(round(w)), int(round(h))


def image_size(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.png':
        return png_size(path)
    if ext == '.svg':
        return svg_size(path)
    return None


def add_img_sizes(text, base_dir):
    """给缺 width/height 的本地 <img> 补上固有尺寸。"""
    def repl(m):
        tag = m.group(0)
        attrs = _attrs(tag)
        src = attrs.get('src')
        if not src or src.startswith(('data:', 'http:', 'https:', '//')):
            return tag
        if attrs.get('width') and attrs.get('height'):
            return tag
        path = unquote(src.split('?')[0].split('#')[0])
        if path.startswith('/'):
            path = os.path.join(ROOT, path.lstrip('/'))
        else:
            path = os.path.join(base_dir, path)
        size = image_size(path)
        if not size:
            return tag
        w, h = size
        extra = []
        if not attrs.get('width'):
            extra.append(f'width="{w}"')
        if not attrs.get('height'):
            extra.append(f'height="{h}"')
        add = ' ' + ' '.join(extra)
        sm = re.search(r'\bsrc\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)', tag, re.I)
        if sm:
            return tag[:sm.end()] + add + tag[sm.end():]
        return tag[:-1].rstrip('/ ') + add + ('/>' if tag.endswith('/>') else '>')

    return IMG_RE.sub(repl, text)


def add_th_scope(text):
    """给 <th> 补 scope；按表格首行是否为纯表头区分列头/行头。"""
    all_tables = []  # 所有 table，按出现顺序
    stack = []       # 当前嵌套的 table
    row = None       # 当前 tr -> {'cells': [...], 'table': t}
    thead = 0        # 当前是否在 <thead> 内
    inserts = []     # (start, end, replacement)

    for m in TAG_RE.finditer(text):
        closing, name, body, _selfclose = m.group(1), m.group(2).lower(), m.group(3), m.group(4)
        if closing:
            if name == 'tr' and row is not None:
                row['table']['rows'].append(row)
                row = None
            elif name == 'thead':
                thead = max(0, thead - 1)
            elif name == 'table' and stack:
                if row is not None:
                    row['table']['rows'].append(row)
                    row = None
                stack.pop()
            continue
        if name == 'table':
            t = {'rows': []}
            all_tables.append(t)
            stack.append(t)
        elif name == 'thead':
            thead += 1
        elif name == 'tr' and stack:
            if row is not None:
                row['table']['rows'].append(row)
            row = {'cells': [], 'table': stack[-1], 'thead': thead > 0}
        elif name in ('th', 'td') and row is not None:
            row['cells'].append({'tag': name, 'start': m.start(), 'end': m.end(),
                                 'attrs': _attrs(body), 'm': m})
        # 表格外的 th（罕见）：不处理

    for t in all_tables:
        for ri, r in enumerate(t['rows']):
            all_th = r['cells'] and all(c['tag'] == 'th' for c in r['cells'])
            for ci, c in enumerate(r['cells']):
                if c['tag'] != 'th' or c['attrs'].get('scope'):
                    continue
                scope = 'col' if (r.get('thead') or all_th or ci > 0) else 'row'
                tag = c['m'].group(0)
                # 在 <th 之后插入 scope，保留原有属性写法
                head_end = tag.lower().index('th') + 2
                new = tag[:head_end] + f' scope="{scope}"' + tag[head_end:]
                inserts.append((c['start'], c['end'], new))

    for start, end, new in sorted(inserts, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def normalize(text, base_dir):
    return add_th_scope(add_img_sizes(text, base_dir))


def walk(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith('.html'):
                yield os.path.join(dirpath, fn)


def main(argv):
    check = '--check' in argv
    args = [a for a in argv if not a.startswith('--')]
    files = []
    if args:
        for p in args:
            p = os.path.abspath(p)
            if os.path.isdir(p):
                files.extend(sorted(walk(p)))
            else:
                files.append(p)
    else:
        files = sorted(walk(ROOT))
    changed = 0
    for path in files:
        rel = os.path.relpath(path, ROOT)
        text = open(path, encoding='utf-8').read()
        new = normalize(text, os.path.dirname(path))
        if new == text:
            continue
        changed += 1
        if check:
            print('would change', rel)
        else:
            open(path, 'w', encoding='utf-8', newline='').write(new)
    print(('would change' if check else 'changed'), changed, 'file(s) of', len(files))
    return 1 if (check and changed) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
