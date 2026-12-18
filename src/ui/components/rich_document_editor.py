# src/ui/components/rich_document_editor.py
"""StudyFlow 完整學習講義所見即所得文件編輯器（WYSIWYG Rich Document Editor）

提供接近 Word / Notion 的正式文件編輯體驗（零外部 CDN 相依、100% 離線可用）：
1. 直接於 A4 風格文件畫布（contenteditable）編輯標題（H1/H2/H3）、段落、粗體、斜體、行內程式碼、無序／有序清單、引用與表格。
2. 支援數學公式編輯面板：插入／點選修改行內公式（$...$）與獨立公式區塊（$$...$$），內建即時數學預覽與常用符號捷徑，
   公式以受保護節點（contenteditable="false" data-latex="..."）嵌入，避免誤刪破壞 LaTeX 語法。
3. 支援區塊操作：新增段落、插入表格、表格增列／增欄、上移區塊、下移區塊、刪除目前區塊。
4. 安全設計：
   - 前端貼上事件攔截為純文字，防止貼入外部惡意樣式或腳本。
   - 編輯內容透過隱藏橋接欄位傳回後端，並由 document_editor_codec.editor_html_to_markdown()
     執行伺服器端嚴格白名單 HTMLParser 清洗，確保絕對無 XSS 且公式完整保留。
"""

from typing import Optional


RICH_DOCUMENT_EDITOR_CSS = """
.sf-ed-shell {
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    background: #FFFFFF;
    overflow: hidden;
    margin: 6px 0 10px 0;
}
.sf-ed-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
    padding: 8px 10px;
    background: #F8FAFC;
    border-bottom: 1px solid #E2E8F0;
}
.sf-ed-group {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding-right: 6px;
    margin-right: 4px;
    border-right: 1px solid #E2E8F0;
}
.sf-ed-group:last-child {
    border-right: none;
    margin-right: 0;
    padding-right: 0;
}
.sf-ed-btn {
    appearance: none;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #1E293B;
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    line-height: 1.4;
    transition: background 0.12s ease, border-color 0.12s ease;
}
.sf-ed-btn:hover {
    background: #EFF6FF;
    border-color: #93C5FD;
    color: #1D4ED8;
}
.sf-ed-btn.is-primary {
    background: #EEF2FF;
    border-color: #A5B4FC;
    color: #3730A3;
}
.sf-ed-btn.is-danger:hover {
    background: #FEF2F2;
    border-color: #FCA5A5;
    color: #B91C1C;
}
.sf-ed-status {
    margin-left: auto;
    font-size: 11.5px;
    color: #64748B;
}
.sf-ed-status.is-dirty {
    color: #B45309;
    font-weight: 600;
}
.sf-ed-math-bar {
    display: none;
    padding: 10px 12px;
    background: #F8FAFC;
    border-bottom: 1px solid #CBD5E1;
}
.sf-ed-math-bar.is-open {
    display: block;
}
.sf-ed-math-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin-bottom: 6px;
}
.sf-ed-math-input {
    flex: 1;
    min-width: 220px;
    padding: 6px 9px;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    font-family: Consolas, monospace;
    font-size: 13px;
    color: #0F172A;
    background: #FFFFFF;
}
.sf-ed-math-preview {
    padding: 7px 10px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    min-height: 30px;
    font-size: 14px;
    color: #0F172A;
    margin-bottom: 6px;
}
.sf-ed-paper-wrap {
    background: #F1F5F9;
    padding: 16px 14px;
    max-height: 600px;
    overflow-y: auto;
}
.sf-ed-canvas {
    max-width: 780px;
    min-height: 340px;
    margin: 0 auto;
    padding: 26px 32px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    color: #1E293B;
    font-size: 14px;
    line-height: 1.72;
    outline: none;
}
.sf-ed-canvas:focus {
    border-color: #93C5FD;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.14);
}
.sf-ed-canvas h1 {
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 1.5px solid #CBD5E1;
    padding-bottom: 4px;
    margin: 16px 0 8px 0;
}
.sf-ed-canvas h2 {
    font-size: 16.5px;
    font-weight: 700;
    color: #1E3A8A;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 3px;
    margin: 14px 0 7px 0;
}
.sf-ed-canvas h3 {
    font-size: 14.5px;
    font-weight: 700;
    color: #0F172A;
    margin: 11px 0 5px 0;
}
.sf-ed-canvas p {
    margin: 5px 0 8px 0;
}
.sf-ed-canvas ul, .sf-ed-canvas ol {
    margin: 5px 0 8px 22px;
    padding: 0;
}
.sf-ed-canvas blockquote {
    margin: 7px 0;
    padding: 6px 10px;
    border-left: 3px solid #64748B;
    background: #F8FAFC;
    color: #334155;
}
.sf-ed-canvas pre {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 8px 10px;
    font-family: Consolas, monospace;
    font-size: 12.5px;
    white-space: pre-wrap;
}
.sf-ed-canvas code {
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 12.5px;
}
.sf-ed-canvas table.sf-ed-table {
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0;
    font-size: 13px;
    table-layout: fixed;
}
.sf-ed-canvas table.sf-ed-table th,
.sf-ed-canvas table.sf-ed-table td {
    border: 1px solid #CBD5E1;
    padding: 6px 8px;
    vertical-align: top;
    word-wrap: break-word;
}
.sf-ed-canvas table.sf-ed-table th {
    background: #F1F5F9;
    font-weight: 700;
    color: #0F172A;
}
.sf-ed-math {
    display: inline-block;
    padding: 1px 6px;
    margin: 0 2px;
    border-radius: 4px;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #0F172A;
    cursor: pointer;
    user-select: none;
    vertical-align: middle;
}
.sf-ed-math:hover, .sf-ed-math-block:hover {
    border-color: #4F46E5;
    background: #E0E7FF;
}
.sf-ed-math-block {
    display: block;
    padding: 8px 12px;
    margin: 8px 0;
    border-radius: 6px;
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3px solid #1D4ED8;
    color: #0F172A;
    cursor: pointer;
    user-select: none;
}
.sf-ed-block-active {
    outline: 1.5px dashed #93C5FD;
    outline-offset: 2px;
}
.sf-ed-frac {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 3px;
    line-height: 1.15;
}
.sf-ed-frac-num {
    border-bottom: 1px solid #0F172A;
    padding: 0 4px 1px 4px;
    font-size: 0.92em;
}
.sf-ed-frac-den {
    padding: 1px 4px 0 4px;
    font-size: 0.92em;
}
.sf-visually-hidden-bridge {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    white-space: nowrap !important;
    border: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
"""


def render_rich_document_editor_html(
    initial_body_html: str,
    *,
    enabled: bool = True,
) -> str:
    """產出完整文件編輯器 HTML 外殼（含工具列、數學公式編輯列與 A4 文件編輯畫布）。"""
    body = initial_body_html.strip() if (initial_body_html and initial_body_html.strip()) else "<p>請先於上方選取一份教材重點筆記，即可開始編輯正式講義。</p>"
    ce_attr = "true" if enabled else "false"
    status_txt = "已就緒（直接點擊文字或公式即可編輯）" if enabled else "尚未選取筆記"

    return f"""
<style>{RICH_DOCUMENT_EDITOR_CSS}</style>
<div class="sf-ed-shell" data-sf-doc-editor="1">
    <div class="sf-ed-toolbar" role="toolbar" aria-label="講義文件編輯工具列">
        <div class="sf-ed-group">
            <button type="button" class="sf-ed-btn" data-ed-block-tag="P" title="正文段落">正文</button>
            <button type="button" class="sf-ed-btn" data-ed-block-tag="H1" title="章節主標題">H1</button>
            <button type="button" class="sf-ed-btn" data-ed-block-tag="H2" title="次標題">H2</button>
            <button type="button" class="sf-ed-btn" data-ed-block-tag="H3" title="小節標題">H3</button>
        </div>
        <div class="sf-ed-group">
            <button type="button" class="sf-ed-btn" data-ed-cmd="bold" title="粗體"><b>B</b></button>
            <button type="button" class="sf-ed-btn" data-ed-cmd="italic" title="斜體"><i>I</i></button>
            <button type="button" class="sf-ed-btn" data-ed-action="inline-code" title="行內程式碼">Code</button>
        </div>
        <div class="sf-ed-group">
            <button type="button" class="sf-ed-btn" data-ed-cmd="insertUnorderedList" title="項目條列">• 條列</button>
            <button type="button" class="sf-ed-btn" data-ed-cmd="insertOrderedList" title="編號清單">1. 編號</button>
            <button type="button" class="sf-ed-btn" data-ed-block-tag="BLOCKQUOTE" title="重點引用區塊">引用</button>
        </div>
        <div class="sf-ed-group">
            <button type="button" class="sf-ed-btn is-primary" data-ed-action="open-math" title="插入或編輯數學公式">∑ 插入公式</button>
            <button type="button" class="sf-ed-btn" data-ed-action="insert-table" title="插入比較對照表">插入表格</button>
            <button type="button" class="sf-ed-btn" data-ed-action="table-add-row" title="目前表格新增一列">＋列</button>
            <button type="button" class="sf-ed-btn" data-ed-action="table-add-col" title="目前表格新增一欄">＋欄</button>
        </div>
        <div class="sf-ed-group">
            <button type="button" class="sf-ed-btn" data-ed-action="block-add" title="於目前區塊下方新增段落">＋區塊</button>
            <button type="button" class="sf-ed-btn" data-ed-action="block-up" title="將目前區塊往上移">↑</button>
            <button type="button" class="sf-ed-btn" data-ed-action="block-down" title="將目前區塊往下移">↓</button>
            <button type="button" class="sf-ed-btn is-danger" data-ed-action="block-delete" title="刪除目前選取區塊">刪除區塊</button>
        </div>
        <span class="sf-ed-status" data-ed-status="1">{status_txt}</span>
    </div>

    <div class="sf-ed-math-bar" data-ed-math-bar="1">
        <div class="sf-ed-math-row">
            <strong style="font-size:12.5px; color:#1E293B;">數學公式編輯器</strong>
            <select class="sf-ed-btn" data-ed-math-display="1" aria-label="公式顯示模式">
                <option value="block">獨立公式區塊（$$...$$）</option>
                <option value="inline">行內公式（$...$）</option>
            </select>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="\\frac{{a}}{{b}}">分數</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="x_{{i}}^{{2}}">上下標</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="\\sum_{{i=1}}^{{n}} x_i">總和 ∑</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="P(A \\mid B) = \\frac{{P(A \\cap B)}}{{P(B)}}">條件機率</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="\\binom{{n}}{{r}} = \\frac{{n!}}{{r!(n-r)!}}">組合 C</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="\\sqrt{{x^2 + y^2}}">根號 √</button>
            <button type="button" class="sf-ed-btn" data-ed-math-snip="\\mu, \\sigma^2, \\pi">希臘字母</button>
        </div>
        <div class="sf-ed-math-row">
            <input type="text" class="sf-ed-math-input" data-ed-math-input="1" placeholder="輸入公式，例如：P(A \\mid B) = \\frac{{P(A \\cap B)}}{{P(B)}}" />
            <button type="button" class="sf-ed-btn is-primary" data-ed-action="math-apply">套用公式</button>
            <button type="button" class="sf-ed-btn" data-ed-action="math-cancel">關閉</button>
        </div>
        <div class="sf-ed-math-preview" data-ed-math-preview="1">即時數學預覽將顯示於此</div>
    </div>

    <div class="sf-ed-paper-wrap">
        <div class="sf-ed-canvas" data-ed-canvas="1" contenteditable="{ce_attr}" spellcheck="false">{body}</div>
    </div>
</div>
"""


RICH_DOCUMENT_EDITOR_JS = r"""
(() => {
    function escHtml(s) {
        return String(s || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function renderLatexPreviewHtml(raw) {
        let s = escHtml(String(raw || "").trim().replace(/^\$+|\$+$/g, ""));
        if (!s) return '<span style="color:#94A3B8;font-size:12px;">輸入公式後將即時顯示數學排版</span>';
        const symMap = [
            [/\\sum(?![A-Za-z])/g, "∑"], [/\\prod(?![A-Za-z])/g, "∏"], [/\\int(?![A-Za-z])/g, "∫"],
            [/\\infty(?![A-Za-z])/g, "∞"], [/\\times(?![A-Za-z])/g, "×"], [/\\cdot(?![A-Za-z])/g, "·"],
            [/\\pm(?![A-Za-z])/g, "±"], [/\\leq?(?![A-Za-z])/g, "≤"], [/\\geq?(?![A-Za-z])/g, "≥"],
            [/\\neq?(?![A-Za-z])/g, "≠"], [/\\approx(?![A-Za-z])/g, "≈"], [/\\notin(?![A-Za-z])/g, "∉"],
            [/\\in(?![A-Za-z])/g, "∈"], [/\\cup(?![A-Za-z])/g, "∪"], [/\\cap(?![A-Za-z])/g, "∩"],
            [/\\subseteq(?![A-Za-z])/g, "⊆"], [/\\subset(?![A-Za-z])/g, "⊂"], [/\\mid(?![A-Za-z])/g, " | "],
            [/\\rightarrow(?![A-Za-z])|\\to(?![A-Za-z])/g, "→"], [/\\Rightarrow(?![A-Za-z])/g, "⇒"],
            [/\\forall(?![A-Za-z])/g, "∀"], [/\\exists(?![A-Za-z])/g, "∃"], [/\\emptyset(?![A-Za-z])/g, "∅"],
            [/\\alpha(?![A-Za-z])/g, "α"], [/\\beta(?![A-Za-z])/g, "β"], [/\\gamma(?![A-Za-z])/g, "γ"],
            [/\\delta(?![A-Za-z])/g, "δ"], [/\\epsilon(?![A-Za-z])/g, "ε"], [/\\theta(?![A-Za-z])/g, "θ"],
            [/\\lambda(?![A-Za-z])/g, "λ"], [/\\mu(?![A-Za-z])/g, "μ"], [/\\pi(?![A-Za-z])/g, "π"],
            [/\\rho(?![A-Za-z])/g, "ρ"], [/\\sigma(?![A-Za-z])/g, "σ"], [/\\Sigma(?![A-Za-z])/g, "Σ"],
            [/\\omega(?![A-Za-z])/g, "ω"], [/\\Omega(?![A-Za-z])/g, "Ω"],
            [/\\cdots(?![A-Za-z])|\\ldots(?![A-Za-z])|\\dots(?![A-Za-z])/g, "…"],
            [/\\binom\{([^{}]+)\}\{([^{}]+)\}/g, "C($1, $2)"],
            [/\\overline\{([^{}]+)\}/g, '<span style="text-decoration:overline;">$1</span>'],
            [/\\sqrt\{([^{}]+)\}/g, "√($1)"],
            [/\\(?:text|mathrm|operatorname)\{([^{}]+)\}/g, "$1"],
            [/\\(?:left|right)(?![A-Za-z])/g, ""],
        ];
        for (const [re, rep] of symMap) s = s.replace(re, rep);
        s = s.replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>");
        s = s.replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>");
        s = s.replace(/_([A-Za-z0-9])/g, "<sub>$1</sub>");
        s = s.replace(/\^([A-Za-z0-9])/g, "<sup>$1</sup>");
        for (let k = 0; k < 2; k++) {
            s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g,
                '<span class="sf-ed-frac"><span class="sf-ed-frac-num">$1</span><span class="sf-ed-frac-den">$2</span></span>');
        }
        return '<span style="font-family:Cambria Math,Segoe UI Symbol,serif;font-size:15px;">' + s + '</span>';
    }

    function getActiveDom(root) {
        const shell = root.querySelector('[data-sf-doc-editor="1"]');
        if (!shell) return null;
        const canvas = shell.querySelector('[data-ed-canvas="1"]');
        if (!canvas) return null;
        return {
            shell,
            toolbar: shell.querySelector('.sf-ed-toolbar'),
            canvas,
            statusEl: shell.querySelector('[data-ed-status="1"]'),
            mathBar: shell.querySelector('[data-ed-math-bar="1"]'),
            mathInput: shell.querySelector('[data-ed-math-input="1"]'),
            mathDispSel: shell.querySelector('[data-ed-math-display="1"]'),
            mathPreview: shell.querySelector('[data-ed-math-preview="1"]'),
            isEditable: canvas.getAttribute('contenteditable') === 'true',
        };
    }

    function initRoot(root) {
        if (!root) return;
        const boundRoots = window.__sfDocEdBoundRoots || (window.__sfDocEdBoundRoots = new WeakSet());
        const stampBound = () => {
            const shell = root.querySelector('[data-sf-doc-editor="1"]');
            if (shell) shell.dataset.sfBound = "1";
        };
        if (boundRoots.has(root)) {
            stampBound();
            return;
        }
        boundRoots.add(root);
        stampBound();

        let savedRange = null;
        let editingMathNode = null;
        let activeTopBlock = null;
        let activeTable = null;
        let syncTimer = null;

        function setStatus(dom, msg, dirty) {
            if (!dom || !dom.statusEl) return;
            dom.statusEl.textContent = msg;
            if (dirty) {
                dom.statusEl.classList.add("is-dirty");
            } else {
                dom.statusEl.classList.remove("is-dirty");
            }
        }

        function syncBridge(markDirty) {
            const dom = getActiveDom(root);
            const bridge = document.querySelector('#sf-doc-editor-bridge textarea, #sf-doc-editor-bridge input');
            if (!bridge || !dom || !dom.canvas) return false;
            const clone = dom.canvas.cloneNode(true);
            clone.querySelectorAll('.sf-ed-block-active').forEach(el => el.classList.remove('sf-ed-block-active'));
            const htmlVal = clone.innerHTML;
            const proto = bridge.tagName === 'TEXTAREA'
                ? window.HTMLTextAreaElement.prototype
                : window.HTMLInputElement.prototype;
            const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
            if (setter) {
                setter.call(bridge, htmlVal);
            } else {
                bridge.value = htmlVal;
            }
            bridge.dispatchEvent(new Event('input', { bubbles: true }));
            bridge.dispatchEvent(new Event('change', { bubbles: true }));
            dom.shell.dataset.sfSyncedLen = String(htmlVal.length);
            if (markDirty) {
                setStatus(dom, "已修改（請點擊下方「儲存講義修改」保存新版本）", true);
            }
            return true;
        }

        function scheduleSync(markDirty) {
            if (syncTimer) clearTimeout(syncTimer);
            syncTimer = setTimeout(() => syncBridge(markDirty), 120);
        }

        function findTopBlock(canvas, node) {
            let cur = node && node.nodeType === 3 ? node.parentElement : node;
            while (cur && cur !== canvas && cur.parentElement !== canvas) {
                cur = cur.parentElement;
            }
            return (cur && cur.parentElement === canvas) ? cur : null;
        }

        function highlightBlock(canvas, blk) {
            if (activeTopBlock && activeTopBlock !== blk && canvas.contains(activeTopBlock)) {
                activeTopBlock.classList.remove('sf-ed-block-active');
            }
            activeTopBlock = (blk && blk.parentElement === canvas) ? blk : null;
            if (activeTopBlock) {
                activeTopBlock.classList.add('sf-ed-block-active');
                if (activeTopBlock.tagName === 'TABLE') {
                    activeTable = activeTopBlock;
                }
            }
        }

        function placeCaretInNode(canvas, node, toEnd) {
            if (!node || !canvas.contains(node)) return;
            canvas.focus();
            const range = document.createRange();
            try {
                range.selectNodeContents(node);
                range.collapse(Boolean(toEnd));
                const sel = window.getSelection();
                sel.removeAllRanges();
                sel.addRange(range);
                savedRange = range.cloneRange();
            } catch (_e) {
                // ignore selection errors on void nodes
            }
        }

        function captureSelection() {
            const dom = getActiveDom(root);
            if (!dom) return;
            const canvas = dom.canvas;
            const sel = window.getSelection();
            if (!sel || sel.rangeCount === 0 || !sel.anchorNode) return;
            if (!canvas.contains(sel.anchorNode)) return;
            try {
                savedRange = sel.getRangeAt(0).cloneRange();
            } catch (_e) {
                // ignore
            }
            const blk = findTopBlock(canvas, sel.anchorNode);
            if (blk) highlightBlock(canvas, blk);
            const anchorEl = sel.anchorNode.nodeType === 3 ? sel.anchorNode.parentElement : sel.anchorNode;
            const tbl = anchorEl ? anchorEl.closest('table') : null;
            if (tbl && canvas.contains(tbl)) {
                activeTable = tbl;
            }
        }

        function ensureCanvasSelection(canvas) {
            const sel = window.getSelection();
            if (sel && sel.rangeCount > 0 && sel.anchorNode && canvas.contains(sel.anchorNode)) {
                return true;
            }
            canvas.focus();
            if (savedRange && canvas.contains(savedRange.startContainer) && canvas.contains(savedRange.endContainer)) {
                const s = window.getSelection();
                s.removeAllRanges();
                s.addRange(savedRange);
                return true;
            }
            let target = (activeTopBlock && canvas.contains(activeTopBlock)) ? activeTopBlock : canvas.firstElementChild;
            if (!target) {
                target = document.createElement('p');
                target.innerHTML = '<br/>';
                canvas.appendChild(target);
            }
            highlightBlock(canvas, target);
            placeCaretInNode(canvas, target, true);
            return true;
        }

        function resolveActiveBlock(canvas) {
            const sel = window.getSelection();
            if (sel && sel.anchorNode && canvas.contains(sel.anchorNode)) {
                const blk = findTopBlock(canvas, sel.anchorNode);
                if (blk) {
                    highlightBlock(canvas, blk);
                    return blk;
                }
            }
            if (activeTopBlock && activeTopBlock.parentElement === canvas) {
                return activeTopBlock;
            }
            const first = canvas.firstElementChild;
            if (first) {
                highlightBlock(canvas, first);
                return first;
            }
            return null;
        }

        function resolveActiveTable(canvas) {
            const sel = window.getSelection();
            if (sel && sel.anchorNode && canvas.contains(sel.anchorNode)) {
                const el = sel.anchorNode.nodeType === 3 ? sel.anchorNode.parentElement : sel.anchorNode;
                const tbl = el ? el.closest('table') : null;
                if (tbl && canvas.contains(tbl)) {
                    activeTable = tbl;
                    return tbl;
                }
            }
            if (activeTable && canvas.contains(activeTable)) {
                return activeTable;
            }
            const blk = resolveActiveBlock(canvas);
            if (blk && blk.tagName === 'TABLE') {
                activeTable = blk;
                return blk;
            }
            const anyTbl = canvas.querySelector('table');
            if (anyTbl) {
                activeTable = anyTbl;
                return anyTbl;
            }
            return null;
        }

        function applyBlockFormat(dom, tagUpper) {
            const canvas = dom.canvas;
            ensureCanvasSelection(canvas);
            const sel = window.getSelection();
            const anchorEl = sel && sel.anchorNode
                ? (sel.anchorNode.nodeType === 3 ? sel.anchorNode.parentElement : sel.anchorNode)
                : null;
            if (tagUpper === 'BLOCKQUOTE' && anchorEl && anchorEl.closest('blockquote') && canvas.contains(anchorEl.closest('blockquote'))) {
                document.execCommand('formatBlock', false, '<P>');
            } else {
                const ok = document.execCommand('formatBlock', false, '<' + tagUpper + '>');
                if (!ok) {
                    document.execCommand('formatBlock', false, tagUpper);
                }
            }
            const blk = resolveActiveBlock(canvas);
            if (blk && tagUpper !== 'BLOCKQUOTE' && blk.tagName !== tagUpper && !['UL', 'OL', 'TABLE', 'DIV'].includes(blk.tagName)) {
                const replacement = document.createElement(tagUpper.toLowerCase());
                replacement.innerHTML = blk.innerHTML;
                blk.replaceWith(replacement);
                highlightBlock(canvas, replacement);
                placeCaretInNode(canvas, replacement, true);
            } else {
                captureSelection();
            }
            syncBridge(true);
        }

        function openMathEditor(dom, existingNode) {
            captureSelection();
            editingMathNode = existingNode || null;
            if (editingMathNode) {
                dom.mathInput.value = editingMathNode.getAttribute('data-latex') || '';
                dom.mathDispSel.value = editingMathNode.getAttribute('data-display') === 'inline' ? 'inline' : 'block';
            } else {
                dom.mathInput.value = '';
                dom.mathDispSel.value = 'block';
            }
            dom.mathPreview.innerHTML = renderLatexPreviewHtml(dom.mathInput.value);
            dom.mathBar.classList.add('is-open');
            setTimeout(() => dom.mathInput.focus(), 0);
        }

        function applyMathFormula(dom) {
            const canvas = dom.canvas;
            const latex = String(dom.mathInput.value || '').trim();
            if (!latex) {
                dom.mathBar.classList.remove('is-open');
                editingMathNode = null;
                return;
            }
            const disp = dom.mathDispSel.value === 'inline' ? 'inline' : 'block';
            const rendered = renderLatexPreviewHtml(latex);
            if (editingMathNode && canvas.contains(editingMathNode)) {
                editingMathNode.setAttribute('data-latex', latex);
                editingMathNode.setAttribute('data-display', disp);
                editingMathNode.className = disp === 'block' ? 'sf-ed-math-block' : 'sf-ed-math';
                editingMathNode.innerHTML = rendered;
            } else if (disp === 'block') {
                const div = document.createElement('div');
                div.className = 'sf-ed-math-block';
                div.setAttribute('contenteditable', 'false');
                div.setAttribute('data-latex', latex);
                div.setAttribute('data-display', 'block');
                div.setAttribute('title', '點擊編輯數學公式');
                div.innerHTML = rendered;
                const pAfter = document.createElement('p');
                pAfter.innerHTML = '<br/>';
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.parentElement === canvas) {
                    blk.after(div, pAfter);
                } else {
                    canvas.appendChild(div);
                    canvas.appendChild(pAfter);
                }
                highlightBlock(canvas, div);
            } else {
                ensureCanvasSelection(canvas);
                const chip = document.createElement('span');
                chip.className = 'sf-ed-math';
                chip.setAttribute('contenteditable', 'false');
                chip.setAttribute('data-latex', latex);
                chip.setAttribute('data-display', 'inline');
                chip.setAttribute('title', '點擊編輯數學公式');
                chip.innerHTML = rendered;
                const spacer = document.createTextNode('\u00A0');
                const sel = window.getSelection();
                if (sel && sel.rangeCount > 0 && canvas.contains(sel.getRangeAt(0).commonAncestorContainer)) {
                    const range = sel.getRangeAt(0);
                    range.deleteContents();
                    range.insertNode(spacer);
                    range.insertNode(chip);
                    range.setStartAfter(spacer);
                    range.collapse(true);
                    sel.removeAllRanges();
                    sel.addRange(range);
                    savedRange = range.cloneRange();
                } else {
                    const blk = resolveActiveBlock(canvas) || canvas;
                    blk.appendChild(chip);
                    blk.appendChild(spacer);
                }
            }
            dom.mathBar.classList.remove('is-open');
            editingMathNode = null;
            syncBridge(true);
        }

        // 所有事件統一委派至穩定的 root（gr.HTML 宿主），確保 Gradio 重繪後絕不重複綁定也不失效
        root.addEventListener('mousedown', (ev) => {
            const dom = getActiveDom(root);
            if (!dom) return;
            const btn = ev.target.closest('button');
            if (!btn) return;
            if ((dom.toolbar && dom.toolbar.contains(btn)) || btn.hasAttribute('data-ed-math-snip')) {
                ev.preventDefault();
            }
        });

        root.addEventListener('input', (ev) => {
            const dom = getActiveDom(root);
            if (!dom) return;
            if (dom.mathInput && ev.target === dom.mathInput) {
                dom.mathPreview.innerHTML = renderLatexPreviewHtml(dom.mathInput.value);
                return;
            }
            if (dom.canvas.contains(ev.target)) {
                scheduleSync(true);
            }
        });

        root.addEventListener('keydown', (ev) => {
            const dom = getActiveDom(root);
            if (!dom || !dom.mathInput || ev.target !== dom.mathInput) return;
            if (ev.key === 'Enter') {
                ev.preventDefault();
                applyMathFormula(dom);
            } else if (ev.key === 'Escape') {
                ev.preventDefault();
                dom.mathBar.classList.remove('is-open');
                editingMathNode = null;
            }
        });

        root.addEventListener('keyup', (ev) => {
            const dom = getActiveDom(root);
            if (dom && dom.canvas.contains(ev.target)) captureSelection();
        });

        root.addEventListener('mouseup', (ev) => {
            const dom = getActiveDom(root);
            if (dom && dom.canvas.contains(ev.target)) captureSelection();
        });

        root.addEventListener('focusin', (ev) => {
            const dom = getActiveDom(root);
            if (dom && dom.canvas.contains(ev.target)) captureSelection();
        });

        root.addEventListener('focusout', (ev) => {
            const dom = getActiveDom(root);
            if (dom && dom.canvas.contains(ev.target)) syncBridge(false);
        });

        root.addEventListener('paste', (ev) => {
            const dom = getActiveDom(root);
            if (!dom || !dom.isEditable || !dom.canvas.contains(ev.target)) return;
            ev.preventDefault();
            const plain = (ev.clipboardData || window.clipboardData)?.getData('text/plain') || '';
            document.execCommand('insertText', false, plain);
            syncBridge(true);
        });

        const onDocSelChange = () => {
            if (!document.contains(root)) {
                document.removeEventListener('selectionchange', onDocSelChange);
                return;
            }
            captureSelection();
        };
        document.addEventListener('selectionchange', onDocSelChange);

        root.addEventListener('click', (ev) => {
            const dom = getActiveDom(root);
            if (!dom) return;

            // 點擊畫布中的數學公式節點
            const mathNode = ev.target.closest('[data-latex]');
            if (mathNode && dom.canvas.contains(mathNode)) {
                if (!dom.isEditable) return;
                ev.preventDefault();
                openMathEditor(dom, mathNode);
                return;
            }

            if (dom.canvas.contains(ev.target)) {
                captureSelection();
                return;
            }

            const btn = ev.target.closest('button');
            if (!btn || !dom.shell.contains(btn)) return;
            ev.preventDefault();
            if (!dom.isEditable) {
                setStatus(dom, "請先於上方選取一份筆記再進行編輯", false);
                return;
            }

            const canvas = dom.canvas;

            // 常用公式片段按鈕
            const snip = btn.getAttribute('data-ed-math-snip');
            if (snip !== null) {
                dom.mathInput.value = dom.mathInput.value ? (dom.mathInput.value + ' ' + snip) : snip;
                dom.mathPreview.innerHTML = renderLatexPreviewHtml(dom.mathInput.value);
                dom.mathInput.focus();
                return;
            }

            // 段落／標題／引用區塊切換
            const blkTag = btn.getAttribute('data-ed-block-tag');
            if (blkTag) {
                applyBlockFormat(dom, blkTag.toUpperCase());
                return;
            }

            // 基本格式命令（粗體、斜體、條列、編號）
            const cmd = btn.getAttribute('data-ed-cmd');
            if (cmd) {
                ensureCanvasSelection(canvas);
                document.execCommand(cmd, false, null);
                captureSelection();
                syncBridge(true);
                return;
            }

            const action = btn.getAttribute('data-ed-action');
            if (!action) return;

            if (action === 'inline-code') {
                ensureCanvasSelection(canvas);
                const sel = window.getSelection();
                const anchorEl = sel && sel.anchorNode
                    ? (sel.anchorNode.nodeType === 3 ? sel.anchorNode.parentElement : sel.anchorNode)
                    : null;
                const existingCode = anchorEl ? anchorEl.closest('code') : null;
                const txt = sel ? sel.toString() : '';
                if (existingCode && canvas.contains(existingCode) && (!txt || txt === existingCode.textContent)) {
                    const textNode = document.createTextNode(existingCode.textContent || '');
                    existingCode.replaceWith(textNode);
                    placeCaretInNode(canvas, textNode, true);
                } else if (txt) {
                    document.execCommand('insertHTML', false, '<code>' + escHtml(txt) + '</code>');
                } else {
                    const codeEl = document.createElement('code');
                    codeEl.textContent = '程式碼';
                    const space = document.createTextNode('\u00A0');
                    if (sel && sel.rangeCount > 0 && canvas.contains(sel.getRangeAt(0).commonAncestorContainer)) {
                        const r = sel.getRangeAt(0);
                        r.insertNode(space);
                        r.insertNode(codeEl);
                        const selectR = document.createRange();
                        selectR.selectNodeContents(codeEl);
                        sel.removeAllRanges();
                        sel.addRange(selectR);
                        savedRange = selectR.cloneRange();
                    }
                }
                captureSelection();
                syncBridge(true);
            } else if (action === 'open-math') {
                openMathEditor(dom, null);
            } else if (action === 'math-cancel') {
                dom.mathBar.classList.remove('is-open');
                editingMathNode = null;
            } else if (action === 'math-apply') {
                applyMathFormula(dom);
            } else if (action === 'insert-table') {
                const tbl = document.createElement('table');
                tbl.className = 'sf-ed-table';
                tbl.innerHTML =
                    '<thead><tr><th>比較面向</th><th>概念 A</th><th>概念 B</th></tr></thead>' +
                    '<tbody><tr><td>定義</td><td>請輸入內容</td><td>請輸入內容</td></tr>' +
                    '<tr><td>適用情境</td><td>請輸入內容</td><td>請輸入內容</td></tr></tbody>';
                const pAfter = document.createElement('p');
                pAfter.innerHTML = '<br/>';
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.parentElement === canvas) {
                    blk.after(tbl, pAfter);
                } else {
                    canvas.appendChild(tbl);
                    canvas.appendChild(pAfter);
                }
                activeTable = tbl;
                highlightBlock(canvas, tbl);
                const firstCell = tbl.querySelector('tbody td');
                if (firstCell) placeCaretInNode(canvas, firstCell, true);
                syncBridge(true);
            } else if (action === 'table-add-row') {
                const tbl = resolveActiveTable(canvas);
                if (tbl && canvas.contains(tbl)) {
                    const cols = tbl.rows[0] ? tbl.rows[0].cells.length : 3;
                    const tbody = tbl.tBodies[0] || tbl.createTBody();
                    const tr = tbody.insertRow();
                    for (let c = 0; c < cols; c++) {
                        const td = tr.insertCell();
                        td.textContent = '請輸入內容';
                    }
                    activeTable = tbl;
                    highlightBlock(canvas, tbl);
                    if (tr.cells[0]) placeCaretInNode(canvas, tr.cells[0], true);
                    syncBridge(true);
                } else {
                    setStatus(dom, "請先插入表格或將游標移至表格內再新增列", false);
                }
            } else if (action === 'table-add-col') {
                const tbl = resolveActiveTable(canvas);
                if (tbl && canvas.contains(tbl)) {
                    let lastHeader = null;
                    for (let r = 0; r < tbl.rows.length; r++) {
                        const row = tbl.rows[r];
                        const isHdr = row.parentElement && row.parentElement.tagName === 'THEAD';
                        const cell = document.createElement(isHdr || r === 0 ? 'th' : 'td');
                        cell.textContent = (isHdr || r === 0) ? '新欄位' : '請輸入內容';
                        row.appendChild(cell);
                        if (r === 0) lastHeader = cell;
                    }
                    activeTable = tbl;
                    highlightBlock(canvas, tbl);
                    if (lastHeader) placeCaretInNode(canvas, lastHeader, true);
                    syncBridge(true);
                } else {
                    setStatus(dom, "請先插入表格或將游標移至表格內再新增欄", false);
                }
            } else if (action === 'block-add') {
                const p = document.createElement('p');
                p.textContent = '請輸入新的段落內容...';
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.parentElement === canvas) {
                    blk.after(p);
                } else {
                    canvas.appendChild(p);
                }
                highlightBlock(canvas, p);
                placeCaretInNode(canvas, p, true);
                syncBridge(true);
            } else if (action === 'block-up') {
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.previousElementSibling) {
                    blk.parentElement.insertBefore(blk, blk.previousElementSibling);
                    highlightBlock(canvas, blk);
                    blk.scrollIntoView({ block: 'nearest' });
                    syncBridge(true);
                }
            } else if (action === 'block-down') {
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.nextElementSibling) {
                    blk.nextElementSibling.after(blk);
                    highlightBlock(canvas, blk);
                    blk.scrollIntoView({ block: 'nearest' });
                    syncBridge(true);
                }
            } else if (action === 'block-delete') {
                const blk = resolveActiveBlock(canvas);
                if (blk && blk.parentElement === canvas) {
                    const next = blk.nextElementSibling || blk.previousElementSibling;
                    if (blk === activeTable) activeTable = null;
                    blk.remove();
                    if (!canvas.children.length) {
                        const p = document.createElement('p');
                        p.innerHTML = '<br/>';
                        canvas.appendChild(p);
                        highlightBlock(canvas, p);
                        placeCaretInNode(canvas, p, false);
                    } else {
                        highlightBlock(canvas, next);
                        if (next) placeCaretInNode(canvas, next, false);
                    }
                    syncBridge(true);
                }
            }
        });

        // Gradio 6 prop 變更監聽：重繪時重置暫存節點參照並維持 data-sf-bound 標記
        const onRerender = () => {
            savedRange = null;
            editingMathNode = null;
            activeTopBlock = null;
            activeTable = null;
            stampBound();
        };
        if (typeof watch === 'function') {
            watch('value', () => setTimeout(onRerender, 0));
        }
        if (typeof MutationObserver !== 'undefined') {
            const obs = new MutationObserver(() => stampBound());
            obs.observe(root, { childList: true, subtree: true });
        }
    }

    const hostRoot = (typeof element !== 'undefined' && element) ? element : document;
    initRoot(hostRoot);
})();
"""
