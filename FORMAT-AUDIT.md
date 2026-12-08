# 全站 HTML 格式审计报告

对照 `std.html`（360 CSS px 移动端排版标准）检查仓库内全部 HTML，并已按报告修复。
审计日期：2026-12-08　视口：360 × 704 CSS px，DPR 3.5（vivo X300 Pro / Chrome 移动版参数）。

## 结论

**初检发现的 4 类问题已全部修复，复测全绿。**

复测（335 个成品页面，360 × 704）：

- 横向溢出：0
- 资源 404 / 加载失败：0
- JS 报错：0
- 宽内容（表格 / 代码块 / 公式）被裁切：0
- 图片被拉伸（对比固有宽高比，容差 5%）：0
- 导航触控目标 < 44 px：0

## 范围

335 个成品页面。不含 19 个 `thellmmath/_src/*.html` 构建片段（不是完整文档）。

| 站点 | 页数 | 编写方式 |
|---|---:|---|
| (根目录) | 2 | 手写 + `std.html` |
| barm | 125 | 手写 |
| bllm | 22 | 手写 |
| bllmmath | 15 | 手写 |
| barmmath | 14 | 手写 |
| deepseek-arch | 6 | 手写 |
| rl-reasoning | 4 | 手写 |
| esl | 24 | 手写（pdf2html） |
| isl | 16 | 手写（pdf2html） |
| rlhf | 22 | 手写（pdf2html） |
| rlhfmath | 7 | 手写（pdf2html） |
| thellm | 24 | 手写（pdf2html） |
| eslmath | 20 | `src/*.md` → 构建 |
| islmath | 15 | `src/*.md` → 构建 |
| thellmmath | 18 | `_src` → 构建 |
| residual | 1 | 手写（远程新增，一并修正） |

## 已修复

### 1　图片缺固有尺寸（原 3252 / 3415）

给 `<img>` 补 `width`/`height`（读取 PNG 文件头 / SVG `width`+`height` 或 `viewBox`）。

修复后：**3393 / 3415**。剩余 22 个是 `rlhf` 各页 lightbox 的占位 `<img alt="放大查看">`，本身没有 `src`，由 `app.js` 点击时动态填图，无法也不应补尺寸。

覆盖：`esl` 1605、`isl` 771、`thellm` 319、`bllm` 196、`thellmmath` 165、`rlhf` 159、`deepseek-arch` 37。

### 2　表格表头缺 `scope`（原 1629 / 1640）

按结构补 `scope`：

- `<thead>` 内的 `th` → `scope="col"`；
- 无 `thead` 但首行全是 `th`（表头行）→ `col`；
- 正文行首个 `th`（行头）→ `scope="row"`。

修复后：**1640 / 1640**。

### 3　thellmmath 的 KaTeX 脚本阻塞（原 18 页）

`thellmmath/build.py` 的页面模板里给 `katex.min.js`、`auto-render.min.js`、`app.js` 加上 `defer`，重新生成。

修复后：全站 0 个未加 `defer`/`async` 的 KaTeX 脚本。

### 4　缺 `<meta name="color-scheme">`（原 61 页）

- 有深色切换的 `bllm`、`deepseek-arch`、`rl-reasoning` → `content="light dark"`；
- 只有浅色的 `bllmmath`、`barmmath` → `content="light"`。

修复后：335 / 335 页都有声明。

## 实现方式

新增 `tools/htmlfmt.py`，无损处理两件事（补 `width`/`height`、补 `scope`），支持：

```sh
python3 tools/htmlfmt.py --check [路径...]   # 只报告
python3 tools/htmlfmt.py --write [路径...]   # 就地修改
```

为了不手改生成站产物，已把同一逻辑接进构建：

- `eslmath/build_site.py`：写入前调用 `normalize()`；表格生成处直接输出 `scope="col"`。
- `thellmmath/build.py`：写入前调用 `normalize()`；模板脚本加 `defer`。
- `islmath/tools/build.mjs`：表格生成函数直接输出 `<th scope="col">`。

三个站点已重新构建，产物与源保持一致；手写站点的 119 个 HTML 已用同一工具批量处理。

## 复测命令

```sh
python3 -m http.server 8765 --bind 127.0.0.1
# 另开终端，用 Playwright（chromium headless）以 360×704、DPR 3.5 逐页加载，
# 断言 scrollWidth === innerWidth，并统计宽内容裁切、图片宽高比、404 与 JS 报错。
```

构建站自带检查也已通过：

- `eslmath`：`html_check.py`、`katex_check.py`（2210 display + 17865 inline，0 错误）
- `islmath`：`check.mjs`、`lint.mjs`、`audit.mjs`（413 条目，覆盖缺口 0）
- `thellmmath`：`check.js`（18 个源文件，0 问题）

## 不是问题（已核实）

- `barm/page-21,22,23,25,31,38,41,75,76.html` 里的 `\(`、`\[` 全部位于 `<pre><code>` 内，是模型原始输出/代码示例，**不应**被 KaTeX 渲染。
- 210 个页面 `lang="en"`：书本身是英文，属于内容语言，不是格式违规。
- 各站 `header` class 叫 `topbar` 或 `bar`、表格滚动容器叫 `tablewrap` / `tw` / `tscroll-x` / `table.tb`：实现不同，但都满足 std.html 的实际要求，未统一。

## 仓库内新增 / 修改

- `std.html`（原样复制）；`assets/css/math.css`、`assets/img/svd-spectrum.svg`（标准页依赖）。
- `tools/htmlfmt.py`（格式修正工具）。
- `eslmath/build_site.py`、`thellmmath/build.py`、`islmath/tools/build.mjs`（接入修正逻辑）。
- 335 个页面中的 120 个手写页 + 三个构建站产物：补 `scope`、`width/height`、`defer`、`color-scheme`。
