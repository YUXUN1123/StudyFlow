# src/ui/styles.py
"""
StudyFlow 全域 CSS 樣式。
遵循現代、極簡、質感美學：
- 不使用過度鮮豔色彩，以 Slate/Indigo/Neutral 灰階與柔和靛藍為主色調
- 嚴謹的資訊層級、俐落的卡片圓角、陰影與邊框
- 響應式排版支援（RWD）
"""

import gradio as gr


LIGHT_MODE_HEAD = """
<meta name="color-scheme" content="light only" />
<link rel="manifest" href="/manifest.json" />
<script>
(function () {
    if (window.StudyFlowPush) return;

    function urlBase64ToUint8Array(base64String) {
        var padding = "=".repeat((4 - (base64String.length % 4)) % 4);
        var base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
        var rawData = window.atob(base64);
        var outputArray = new Uint8Array(rawData.length);
        for (var i = 0; i < rawData.length; ++i) {
            outputArray[i] = rawData.charCodeAt(i);
        }
        return outputArray;
    }

    function detectDeviceInfo() {
        var ua = navigator.userAgent || "";
        var platform = navigator.platform || "";
        var browser = "Browser";
        if (/Edg\//i.test(ua)) browser = "Edge";
        else if (/Chrome\//i.test(ua) && !/Edg\//i.test(ua)) browser = "Chrome";
        else if (/Firefox\//i.test(ua)) browser = "Firefox";
        else if (/Safari\//i.test(ua) && !/Chrome\//i.test(ua)) browser = "Safari";

        var os = "Desktop";
        if (/iPhone/i.test(ua)) os = "iPhone";
        else if (/iPad/i.test(ua)) os = "iPad";
        else if (/Android/i.test(ua)) os = "Android";
        else if (/Windows/i.test(ua)) os = "Windows";
        else if (/Macintosh|Mac OS/i.test(ua)) os = "macOS";
        else if (/Linux/i.test(ua)) os = "Linux";

        return {
            device_label: os + " " + browser,
            platform: platform || os,
            browser: browser,
            user_agent: ua.slice(0, 300)
        };
    }

    function setFeedback(msg, level) {
        var el = document.getElementById("sf-push-feedback");
        if (!el) return;
        var bg = "#F8FAFC", border = "#CBD5E1", color = "#334155";
        if (level === "success") { bg = "#ECFDF5"; border = "#A7F3D0"; color = "#065F46"; }
        else if (level === "warn") { bg = "#FFFBEB"; border = "#FDE68A"; color = "#92400E"; }
        else if (level === "error") { bg = "#FEF2F2"; border = "#FECACA"; color = "#991B1B"; }
        el.style.display = msg ? "block" : "none";
        el.style.background = bg;
        el.style.borderColor = border;
        el.style.color = color;
        el.textContent = msg || "";
    }

    function escapeHtml(str) {
        return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function updatePermBadge() {
        var el = document.getElementById("sf-push-perm-status");
        if (!el) return;
        if (!("Notification" in window) || !("serviceWorker" in navigator) || !("PushManager" in window)) {
            el.textContent = "此瀏覽器不支援 Web Push（iOS Safari 請先加入主畫面）";
            return;
        }
        var p = Notification.permission;
        if (p === "granted") el.textContent = "已授權通知權限";
        else if (p === "denied") el.textContent = "已封鎖通知（請至瀏覽器網站設定重新允許）";
        else el.textContent = "尚未授權通知權限";
    }

    async function fetchJson(url, opts) {
        var res = await fetch(url, Object.assign({ credentials: "same-origin" }, opts || {}));
        var data = {};
        try { data = await res.json(); } catch (e) {}
        return { ok: res.ok, status: res.status, data: data };
    }

    async function refreshDevices() {
        updatePermBadge();
        var listEl = document.getElementById("sf-push-device-list");
        if (!listEl) return;
        var res = await fetchJson("/api/push/subscriptions", { method: "GET" });
        if (res.status === 401) {
            listEl.innerHTML = '<div class="sf-push-empty">僅限已登入 Google 帳號管理跨裝置推播；訪客請使用右上角站內通知。</div>';
            return;
        }
        if (!res.ok) {
            listEl.innerHTML = '<div class="sf-push-empty">無法載入推播裝置清單。</div>';
            return;
        }
        var items = (res.data && res.data.devices) || [];
        if (!items.length) {
            listEl.innerHTML = '<div class="sf-push-empty">尚未綁定任何推播裝置。可點擊上方「啟用此裝置推播」完成註冊。</div>';
            return;
        }
        var html = items.map(function (d) {
            var sid = escapeHtml(d.subscription_id);
            var label = escapeHtml(d.device_label || "未命名裝置");
            var meta = [d.platform, d.browser].filter(Boolean).map(escapeHtml).join(" · ");
            var badge = d.enabled
                ? '<span class="sf-push-badge sf-push-badge-on">已啟用</span>'
                : '<span class="sf-push-badge sf-push-badge-off">已停用</span>';
            var toggleLabel = d.enabled ? "停用" : "啟用";
            var nextEnabled = d.enabled ? "false" : "true";
            var lastStatus = d.last_push_status ? ("最近狀態：" + escapeHtml(d.last_push_status)) : "尚未發送推播";
            return (
                '<div class="sf-push-device-item">' +
                    '<div class="sf-push-device-info">' +
                        '<div class="sf-push-device-title">' + label + " " + badge + '</div>' +
                        '<div class="sf-push-device-meta">' + (meta ? meta + " · " : "") + lastStatus + '</div>' +
                    '</div>' +
                    '<div class="sf-push-device-actions">' +
                        '<button type="button" class="sf-push-btn" onclick="window.StudyFlowPush.sendTest(\'' + sid + '\')">發送測試推播</button>' +
                        '<button type="button" class="sf-push-btn" onclick="window.StudyFlowPush.toggleDevice(\'' + sid + '\',' + nextEnabled + ')">' + toggleLabel + '</button>' +
                        '<button type="button" class="sf-push-btn sf-push-btn-danger" onclick="window.StudyFlowPush.removeDevice(\'' + sid + '\')">移除</button>' +
                    '</div>' +
                '</div>'
            );
        }).join("");
        listEl.innerHTML = html;
    }

    async function enableCurrentDevice() {
        updatePermBadge();
        if (!("Notification" in window) || !("serviceWorker" in navigator) || !("PushManager" in window)) {
            setFeedback("目前瀏覽器不支援 Web Push。若使用 iOS Safari，請先將 StudyFlow 加入主畫面後再啟用。", "warn");
            return;
        }
        var keyRes = await fetchJson("/api/push/vapid-public-key", { method: "GET" });
        if (keyRes.status === 401) {
            setFeedback("請先登入 Google 帳號後再啟用跨裝置推播。", "warn");
            return;
        }
        if (!keyRes.ok || !keyRes.data || !keyRes.data.enabled || !keyRes.data.public_key) {
            setFeedback("伺服器尚未設定 VAPID 推播金鑰，目前無法啟用瀏覽器推播。", "warn");
            return;
        }
        var perm = Notification.permission;
        if (perm === "default") {
            perm = await Notification.requestPermission();
        }
        updatePermBadge();
        if (perm !== "granted") {
            setFeedback("未取得瀏覽器通知權限，請於瀏覽器網站設定允許通知後再試。", "warn");
            return;
        }
        try {
            var reg = await navigator.serviceWorker.register("/sw.js", { scope: "/" });
            await navigator.serviceWorker.ready;
            var existing = await reg.pushManager.getSubscription();
            var sub = existing || await reg.pushManager.subscribe({
                userVisibleOnly: true,
                applicationServerKey: urlBase64ToUint8Array(keyRes.data.public_key)
            });
            var payload = Object.assign({ subscription: sub.toJSON() }, detectDeviceInfo());
            var saveRes = await fetchJson("/api/push/subscribe", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (!saveRes.ok) {
                setFeedback((saveRes.data && saveRes.data.detail) || "註冊推播裝置失敗。", "error");
                return;
            }
            setFeedback("已啟用此裝置的跨裝置推播通知。", "success");
            await refreshDevices();
        } catch (err) {
            setFeedback("註冊瀏覽器推播失敗：" + (err && err.message ? err.message : String(err)), "error");
        }
    }

    async function disableCurrentDevice() {
        try {
            var endpoint = "";
            if ("serviceWorker" in navigator) {
                var reg = await navigator.serviceWorker.getRegistration("/");
                if (reg && reg.pushManager) {
                    var sub = await reg.pushManager.getSubscription();
                    if (sub) {
                        endpoint = sub.endpoint || "";
                        await sub.unsubscribe();
                    }
                }
            }
            if (endpoint) {
                await fetchJson("/api/push/unsubscribe", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ endpoint: endpoint, mode: "delete" })
                });
            }
            setFeedback("已取消此裝置的推播訂閱（不影響其他已綁定裝置）。", "info");
            await refreshDevices();
        } catch (err) {
            setFeedback("停用此裝置推播失敗：" + (err && err.message ? err.message : String(err)), "error");
        }
    }

    async function toggleDevice(subscriptionId, enabled) {
        var res = await fetchJson("/api/push/toggle", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ subscription_id: subscriptionId, enabled: !!enabled })
        });
        if (!res.ok) {
            setFeedback((res.data && res.data.detail) || "更新裝置狀態失敗。", "error");
            return;
        }
        setFeedback(enabled ? "已啟用該裝置推播。" : "已停用該裝置推播。", "success");
        await refreshDevices();
    }

    async function removeDevice(subscriptionId) {
        var res = await fetchJson("/api/push/unsubscribe", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ subscription_id: subscriptionId, mode: "delete" })
        });
        if (!res.ok) {
            setFeedback((res.data && res.data.detail) || "移除裝置失敗。", "error");
            return;
        }
        setFeedback("已移除該裝置推播綁定。", "info");
        await refreshDevices();
    }

    async function sendTest(subscriptionId) {
        setFeedback("正在發送測試推播...", "info");
        var res = await fetchJson("/api/push/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ subscription_id: subscriptionId })
        });
        if (!res.ok) {
            setFeedback((res.data && res.data.detail) || "測試推播發送失敗。", "warn");
            await refreshDevices();
            return;
        }
        setFeedback("測試推播已送出，請留意裝置系統通知。", "success");
        await refreshDevices();
    }

    window.StudyFlowPush = {
        refreshDevices: refreshDevices,
        enableCurrentDevice: enableCurrentDevice,
        disableCurrentDevice: disableCurrentDevice,
        toggleDevice: toggleDevice,
        removeDevice: removeDevice,
        sendTest: sendTest,
        updatePermBadge: updatePermBadge
    };
})();
</script>
<script>
(function () {
    function enforceLight() {
        if (document.documentElement) {
            document.documentElement.classList.remove("dark");
            document.documentElement.style.colorScheme = "light";
        }
        if (document.body) {
            document.body.classList.remove("dark");
            document.body.style.colorScheme = "light";
        }
    }
    enforceLight();
    document.addEventListener("DOMContentLoaded", function () {
        enforceLight();
        var obs = new MutationObserver(enforceLight);
        obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
        if (document.body) {
            obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
        }
    });
})();
</script>
<script>
(function () {
    if (window.__sfBackToTopInit) return;
    window.__sfBackToTopInit = true;

    var THRESHOLD = 240;
    var activeNestedEl = null;
    var rafPending = false;

    function isElementVisible(el) {
        if (!el || !el.isConnected) return false;
        if (el === document.documentElement || el === document.body) return true;
        return !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
    }

    function isInsideSidebar(el) {
        return !!(el && el.closest && el.closest(".sf-sidebar-col"));
    }

    function isInsideMainContent(el) {
        return !!(el && el.closest && el.closest(".sf-main-content"));
    }

    function getPrimaryScrollTop() {
        var docTop = Math.max(
            window.scrollY || 0,
            document.documentElement ? document.documentElement.scrollTop : 0,
            document.body ? document.body.scrollTop : 0
        );
        var gradioEl = document.querySelector(".gradio-container");
        var mainEl = document.querySelector(".sf-main-content");
        var gradioTop = gradioEl ? (gradioEl.scrollTop || 0) : 0;
        var mainTop = mainEl ? (mainEl.scrollTop || 0) : 0;
        return Math.max(docTop, gradioTop, mainTop);
    }

    function getMaxScrollTop() {
        var top = getPrimaryScrollTop();
        if (activeNestedEl && isElementVisible(activeNestedEl) && isInsideMainContent(activeNestedEl)) {
            top = Math.max(top, activeNestedEl.scrollTop || 0);
        } else {
            activeNestedEl = null;
        }
        return top;
    }

    function ensureButton() {
        var btn = document.getElementById("sf-back-to-top");
        if (btn) return btn;
        if (!document.body) return null;
        btn = document.createElement("button");
        btn.id = "sf-back-to-top";
        btn.type = "button";
        btn.setAttribute("aria-label", "回到頂部");
        btn.setAttribute("title", "回到頂部");
        btn.innerHTML = '<span class="sf-btt-icon" aria-hidden="true">&#8593;</span><span class="sf-btt-label">回到頂部</span>';
        btn.addEventListener("click", function () {
            try {
                window.scrollTo({ top: 0, behavior: "smooth" });
            } catch (e) {
                window.scrollTo(0, 0);
            }
            var targets = [];
            var gradioEl = document.querySelector(".gradio-container");
            var mainEl = document.querySelector(".sf-main-content");
            if (gradioEl && gradioEl.scrollTop > 0) targets.push(gradioEl);
            if (mainEl && mainEl.scrollTop > 0) targets.push(mainEl);
            if (activeNestedEl && isElementVisible(activeNestedEl) && activeNestedEl.scrollTop > 0) {
                targets.push(activeNestedEl);
            }
            if (mainEl) {
                var nested = mainEl.querySelectorAll("*");
                for (var i = 0; i < nested.length; i++) {
                    var el = nested[i];
                    if (el.scrollTop > 0 && isElementVisible(el) && targets.indexOf(el) === -1) {
                        targets.push(el);
                    }
                }
            }
            targets.forEach(function (el) {
                try {
                    el.scrollTo({ top: 0, behavior: "smooth" });
                } catch (e) {
                    el.scrollTop = 0;
                }
            });
        });
        document.body.appendChild(btn);
        return btn;
    }

    function updateVisibility() {
        rafPending = false;
        var btn = ensureButton();
        if (!btn) return;
        var shouldShow = getMaxScrollTop() >= THRESHOLD;
        if (shouldShow) {
            btn.classList.add("sf-back-to-top-visible");
        } else {
            btn.classList.remove("sf-back-to-top-visible");
        }
    }

    function scheduleUpdate() {
        if (rafPending) return;
        rafPending = true;
        window.requestAnimationFrame(updateVisibility);
    }

    function handleScroll(evt) {
        var target = evt && evt.target;
        if (target && target !== document && target !== window) {
            if (isInsideSidebar(target)) return;
            if (isInsideMainContent(target) && target.scrollHeight > target.clientHeight + 4) {
                activeNestedEl = target;
            }
        }
        scheduleUpdate();
    }

    function mount() {
        ensureButton();
        window.addEventListener("scroll", handleScroll, { passive: true });
        document.addEventListener("scroll", handleScroll, true);
        window.addEventListener("resize", scheduleUpdate, { passive: true });
        document.addEventListener("click", function (evt) {
            var t = evt && evt.target;
            if (t && t.closest && t.closest(".sf-nav-btn, .brand-home-btn, .sf-bottom-settings-btn")) {
                activeNestedEl = null;
                setTimeout(scheduleUpdate, 120);
                setTimeout(scheduleUpdate, 350);
            }
        }, true);
        var mainEl = document.querySelector(".sf-main-content");
        if (mainEl && window.MutationObserver) {
            var pageObs = new MutationObserver(scheduleUpdate);
            pageObs.observe(mainEl, { attributes: true, subtree: true, attributeFilter: ["class", "style", "hidden"] });
        }
        scheduleUpdate();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", mount);
    } else {
        mount();
    }
})();
</script>
<script>
(function () {
    if (window.__sfNotifBridgeInit) return;
    window.__sfNotifBridgeInit = true;

    function clickGradioBtn(elemId) {
        var root = document.getElementById(elemId);
        if (!root) return;
        var btn = root.tagName === "BUTTON" ? root : root.querySelector("button");
        if (btn) btn.click();
    }

    window.__sfOpenNotifDrawer = function () {
        clickGradioBtn("sf-notif-open-trigger");
    };

    window.__sfCloseNotifDrawer = function () {
        clickGradioBtn("sf-notif-close-btn");
    };

    window.__sfNotifAction = function (btnEl) {
        if (!btnEl) return;
        var action = btnEl.getAttribute("data-sf-action") || "";
        var nid = btnEl.getAttribute("data-sf-nid") || "";
        var target = btnEl.getAttribute("data-sf-target") || "";
        var box = document.getElementById("sf-notif-action-input");
        if (!box) return;
        var inp = box.querySelector("textarea, input");
        if (!inp) return;
        var payload = JSON.stringify({ action: action, nid: nid, target: target, ts: Date.now() });
        var proto = inp.tagName === "TEXTAREA" ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
        var setter = Object.getOwnPropertyDescriptor(proto, "value");
        if (setter && setter.set) {
            setter.set.call(inp, payload);
        } else {
            inp.value = payload;
        }
        inp.dispatchEvent(new Event("input", { bubbles: true }));
        setTimeout(function () {
            clickGradioBtn("sf-notif-action-trigger");
        }, 20);
    };

    document.addEventListener("keydown", function (evt) {
        if (evt.key === "Escape") {
            var drawer = document.querySelector(".sf-notif-drawer");
            if (drawer && drawer.offsetParent !== null) {
                window.__sfCloseNotifDrawer();
            }
        }
    });
})();
</script>
<script>
(function () {
    if (window.StudyFlowTime) return;

    function formatIso(iso, fmt, timeZone) {
        if (!iso) return "";
        var d = new Date(iso);
        if (isNaN(d.getTime())) return iso;
        var opts = { hour12: false };
        if (timeZone) opts.timeZone = timeZone;
        if (fmt === "date") {
            opts.year = "numeric";
            opts.month = "2-digit";
            opts.day = "2-digit";
        } else if (fmt === "short") {
            opts.month = "2-digit";
            opts.day = "2-digit";
            opts.hour = "2-digit";
            opts.minute = "2-digit";
        } else if (fmt === "datetime_sec") {
            opts.year = "numeric";
            opts.month = "2-digit";
            opts.day = "2-digit";
            opts.hour = "2-digit";
            opts.minute = "2-digit";
            opts.second = "2-digit";
        } else {
            opts.year = "numeric";
            opts.month = "2-digit";
            opts.day = "2-digit";
            opts.hour = "2-digit";
            opts.minute = "2-digit";
        }
        try {
            var parts = new Intl.DateTimeFormat("en-CA", opts).formatToParts(d);
            var map = {};
            for (var i = 0; i < parts.length; i++) {
                map[parts[i].type] = parts[i].value;
            }
            var h = map.hour === "24" ? "00" : (map.hour || "00");
            if (fmt === "date") {
                return map.year + "/" + map.month + "/" + map.day;
            }
            if (fmt === "short") {
                return map.month + "/" + map.day + " " + h + ":" + (map.minute || "00");
            }
            if (fmt === "datetime_sec") {
                return map.year + "/" + map.month + "/" + map.day + " " + h + ":" + (map.minute || "00") + ":" + (map.second || "00");
            }
            return map.year + "/" + map.month + "/" + map.day + " " + h + ":" + (map.minute || "00");
        } catch (e) {
            return new Intl.DateTimeFormat(undefined, opts).format(d);
        }
    }

    function formatElement(el) {
        if (!el || !el.getAttribute) return;
        var iso = el.getAttribute("datetime") || "";
        if (!iso) return;
        var fmt = el.getAttribute("data-sf-time-format") || "datetime";
        if (el.getAttribute("data-sf-formatted-iso") === iso && el.getAttribute("data-sf-formatted-fmt") === fmt) {
            return;
        }
        var formatted = formatIso(iso, fmt);
        if (formatted) {
            el.textContent = formatted;
            el.setAttribute("data-sf-formatted-iso", iso);
            el.setAttribute("data-sf-formatted-fmt", fmt);
        }
    }

    var UTC_ISO_EXACT_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$/;

    function formatPlainIsoCell(el) {
        if (!el || !el.childNodes || el.childNodes.length !== 1) return;
        if (el.firstChild.nodeType !== 3) return;
        var raw = (el.textContent || "").trim();
        if (!UTC_ISO_EXACT_RE.test(raw)) return;
        if (el.getAttribute("data-sf-formatted-iso") === raw) return;
        var formatted = formatIso(raw, "datetime");
        if (formatted) {
            el.textContent = formatted;
            el.setAttribute("data-sf-formatted-iso", raw);
        }
    }

    function formatAll(root) {
        var scope = root || document;
        if (!scope || !scope.querySelectorAll) return;
        if (scope.matches && scope.matches("time.sf-local-time[datetime]")) {
            formatElement(scope);
        }
        var nodes = scope.querySelectorAll("time.sf-local-time[datetime]");
        for (var i = 0; i < nodes.length; i++) {
            formatElement(nodes[i]);
        }
        var cells = scope.querySelectorAll("td span, td");
        for (var j = 0; j < cells.length; j++) {
            formatPlainIsoCell(cells[j]);
        }
    }

    window.StudyFlowTime = {
        formatIso: formatIso,
        formatAll: formatAll
    };

    function startObserver() {
        formatAll(document);
        if (typeof MutationObserver === "undefined" || !document.body) return;
        var scheduled = false;
        var observer = new MutationObserver(function () {
            if (scheduled) return;
            scheduled = true;
            requestAnimationFrame(function () {
                scheduled = false;
                formatAll(document);
            });
        });
        observer.observe(document.body, { childList: true, subtree: true });
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", startObserver);
    } else {
        startObserver();
    }
})();
</script>
"""


def create_studyflow_theme() -> gr.themes.Soft:
    """建立 StudyFlow 統一亮色 Professional Academic 主題，將所有暗色 Token 對齊亮色值避免深色偏好覆蓋"""
    theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Noto Sans TC"), "sans-serif"],
    ).set(
        body_background_fill="#F8FAFC",
        body_text_color="#0F172A",
        body_text_color_subdued="#64748B",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#F8FAFC",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        block_label_background_fill="#F1F5F9",
        block_label_border_color="#E2E8F0",
        block_label_text_color="#334155",
        block_title_text_color="#1E293B",
        border_color_primary="#E2E8F0",
        border_color_accent="#BFDBFE",
        input_background_fill="#FFFFFF",
        input_background_fill_focus="#FFFFFF",
        input_border_color="#CBD5E1",
        input_placeholder_color="#94A3B8",
        button_secondary_background_fill="#F8FAFC",
        button_secondary_background_fill_hover="#F1F5F9",
        button_secondary_text_color="#1E293B",
        button_secondary_border_color="#CBD5E1",
        checkbox_background_color="#FFFFFF",
        checkbox_label_background_fill="#F8FAFC",
        checkbox_label_background_fill_hover="#F1F5F9",
        checkbox_label_background_fill_selected="#EFF6FF",
        checkbox_label_text_color="#334155",
        checkbox_label_text_color_selected="#1D4ED8",
        checkbox_label_border_color="#E2E8F0",
        table_even_background_fill="#FFFFFF",
        table_odd_background_fill="#F8FAFC",
        table_row_focus="#EFF6FF",
        table_border_color="#E2E8F0",
        table_text_color="#0F172A",
    )
    # 將 Gradio 6 全部 *_dark Token 完整對齊亮色值，即使作業系統為深色偏好也不切換暗色介面
    for attr in list(vars(theme).keys()):
        if attr.endswith("_dark"):
            light_attr = attr[:-5]
            if hasattr(theme, light_attr):
                setattr(theme, attr, getattr(theme, light_attr))
    return theme


CUSTOM_CSS = """
/* 全域重設、亮色語意鎖定與字型 */
:root, html, body, body.dark, .dark, .gradio-container, .dark .gradio-container {
    color-scheme: light !important;
    --sf-primary: #3B82F6;
    --sf-primary-dark: #1D4ED8;
    --sf-primary-light: #EFF6FF;
    --sf-accent: #6366F1;
    --sf-bg: #F8FAFC;
    --sf-card-bg: #FFFFFF;
    --sf-border: #E2E8F0;
    --sf-text-main: #0F172A;
    --sf-text-muted: #64748B;
    --sf-success: #10B981;
    --sf-warning: #F59E0B;
}

body, .gradio-container {
    background-color: var(--sf-bg) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans TC", sans-serif !important;
    color: var(--sf-text-main) !important;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: clip;
}

/* 防止 Gradio .prose / .dark 規則覆蓋自訂 HTML 卡片內文字顏色 */
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose span,
.gradio-container .prose strong,
.gradio-container .prose div,
.gradio-container .prose li {
    color: inherit;
}

/* 隱藏 Gradio 預設頁尾干擾 */
footer {
    display: none !important;
}

/* 主容器響應式版面：桌機與筆電左右並排、平板與手機自動單欄且不橫向溢出 */
.main-wrapper {
    width: 100% !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 12px 20px !important;
    box-sizing: border-box !important;
    align-items: flex-start !important;
    gap: 20px !important;
}

@media (min-width: 960px) {
    .main-wrapper {
        flex-wrap: nowrap !important;
    }
    .main-wrapper > .sidebar-panel,
    .main-wrapper > .sf-sidebar-col {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        bottom: 0 !important;
        width: 260px !important;
        box-sizing: border-box !important;
        height: 100vh !important;
        height: 100dvh !important;
        max-height: 100vh !important;
        max-height: 100dvh !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-start !important;
        gap: 8px !important;
        overflow: hidden !important;
        z-index: 40 !important;
    }
    .main-wrapper > .sf-sidebar-col > .sidebar-panel {
        flex: 1 1 auto !important;
        min-height: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        overflow: hidden !important;
        gap: 8px !important;
    }
    .main-wrapper > .sf-sidebar-col > .sidebar-panel > .brand-home-btn {
        flex: 0 0 auto !important;
    }
    .main-wrapper > .sf-sidebar-col .sf-nav-list {
        flex: 1 1 auto !important;
        min-height: 0 !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        gap: 4px !important;
    }
    .main-wrapper > .sf-sidebar-col > .sf-sidebar-bottom-row {
        flex: 0 0 auto !important;
        margin-top: auto !important;
    }
    .main-wrapper > .sf-main-content {
        margin-left: 260px !important;
        width: calc(100% - 260px) !important;
        min-width: 0 !important;
        background: #F8FAFC !important;
        flex: 1 1 0% !important;
    }
    .sf-mobile-nav-toggle {
        display: none !important;
    }
}

@media (max-width: 959px) {
    .main-wrapper {
        flex-direction: column !important;
        flex-wrap: wrap !important;
        padding: 10px 12px !important;
        gap: 12px !important;
    }
    .main-wrapper > .sidebar-panel,
    .main-wrapper > .sf-sidebar-col,
    .main-wrapper > .sf-main-content {
        flex: none !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        margin-left: 0 !important;
        position: relative !important;
        height: auto !important;
    }
    .sf-mobile-nav-toggle {
        display: inline-flex !important;
        align-items: center !important;
        gap: 6px !important;
        background: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 6px !important;
        padding: 6px 10px !important;
        font-size: 12.5px !important;
        font-weight: 600 !important;
        cursor: pointer !important;
        margin-bottom: 8px !important;
    }
    .sf-sidebar-col:not(.sf-mobile-open) .sf-nav-list,
    .sf-sidebar-col:not(.sf-mobile-open) .sf-sidebar-bottom-row,
    .sf-sidebar-col:not(.sf-mobile-open) .sf-account-entry,
    .sf-sidebar-col:not(.sf-mobile-open) .sf-sys-status {
        display: none !important;
    }
}

/* 下拉選單長文字右側保留足夠間距，避免與箭頭重疊 */
.gradio-dropdown .secondary-wrap input,
.gradio-dropdown .wrap-inner input,
.sf-exam-dropdown input {
    padding-right: 34px !important;
    text-overflow: ellipsis !important;
    overflow: hidden !important;
}

.sf-exam-dropdown .secondary-wrap {
    padding-right: 28px !important;
}

/* 錯題與資料表格在寬容器下維持清晰易讀與平滑捲動 */
.gradio-dataframe {
    width: 100% !important;
    max-width: 100% !important;
}

/* 品牌 Logo 區 */
.brand-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
}

.brand-icon {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #2563EB, #4F46E5);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-weight: 800;
    font-size: 18px;
    box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
}

.brand-title {
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}

.brand-subtitle {
    font-size: 12px;
    color: var(--sf-text-muted);
    margin: 0;
}

/* 左側導覽列按鈕群 */
html, body, .gradio-container {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}
.sf-sidebar-col {
    background: #0F172A !important;
    border-right: 1px solid #1E293B !important;
    color: #E2E8F0 !important;
    padding: 14px 12px !important;
}
.sf-sidebar-col .sidebar-panel,
.sf-sidebar-col .nav-radio,
.sf-sidebar-col .nav-radio > fieldset {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
    background: #FFFFFF;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
    margin-bottom: 16px;
}

.sidebar-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--sf-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
    padding-left: 4px;
}

.brand-home-btn button,
button.brand-home-btn {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    color: #F8FAFC !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    padding: 10px 12px !important;
    border-radius: 8px !important;
    margin-bottom: 10px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
.brand-home-btn button:hover,
button.brand-home-btn:hover {
    background: #334155 !important;
    border-color: #0D9488 !important;
}
html, body, .gradio-container {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}
.sf-sidebar-col {
    background: #0F172A !important;
    border-right: 1px solid #1E293B !important;
    color: #E2E8F0 !important;
    padding: 14px 12px !important;
}
.sf-sidebar-col .sidebar-panel,
.sf-sidebar-col .nav-radio,
.sf-sidebar-col .nav-radio > fieldset {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
    background: transparent !important;
    border: none !important;
}
.sf-nav-list {
    display: flex !important;
    flex-direction: column !important;
    gap: 2px !important;
    flex: 1 1 auto !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
.sf-nav-btn button,
button.sf-nav-btn {
    width: 100% !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 5px 10px !important;
    margin: 0 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #E2E8F0 !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
    box-shadow: none !important;
    transition: background-color 0.12s ease, color 0.12s ease !important;
}
.sf-nav-btn button:hover,
button.sf-nav-btn:hover {
    background: #1E293B !important;
    color: #FFFFFF !important;
}
/* 左側側邊欄底部：個人設定與登入／帳號按鍵維持同一行（100% 縮放不換行、不重疊） */
.sf-sidebar-bottom-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 6px !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
    margin-top: auto !important;
    padding-top: 10px !important;
    border-top: 1px solid #1E293B !important;
    background: transparent !important;
}
.sf-sidebar-bottom-row > * {
    min-width: 0 !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sf-sidebar-bottom-row .block,
.sf-sidebar-bottom-row .form,
.sf-sidebar-bottom-row .wrap,
.sf-sidebar-bottom-row .html-container,
.sf-sidebar-bottom-row .gradio-html,
.sf-sidebar-bottom-row .gradio-button {
    min-width: 0 !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}
.sf-sidebar-bottom-row > *:first-child {
    flex: 0 0 auto !important;
    width: auto !important;
}
.sf-sidebar-bottom-row > *:last-child {
    flex: 1 1 0% !important;
    width: auto !important;
    min-width: 0 !important;
}
.sf-bottom-settings-btn button,
button.sf-bottom-settings-btn {
    width: auto !important;
    min-width: 0 !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 10px !important;
    margin: 0 !important;
    white-space: nowrap !important;
    justify-content: center !important;
    text-align: center !important;
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #E2E8F0 !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}
.sf-bottom-settings-btn button:hover,
button.sf-bottom-settings-btn:hover {
    background: #334155 !important;
    border-color: #475569 !important;
}
.sf-account-inline-wrap,
.sf-account-inline-wrap .prose {
    width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sf-nav-btn.primary button,
button.sf-nav-btn.primary {
    background: #0F766E !important;
    color: #FFFFFF !important;
    border-color: #14B8A6 !important;
    font-weight: 600 !important;
}
.nav-radio label:hover {
    background: #1E293B !important;
    color: #F8FAFC !important;
}
.nav-radio label.selected {
    background: #0F766E !important;
    color: #FFFFFF !important;
    border-color: #14B8A6 !important;
    font-weight: 600 !important;
}
    display: flex !important;
    align-items: center !important;
    padding: 10px 14px !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: #334155 !important;
    cursor: pointer !important;
    transition: all 0.15s ease-in-out !important;
    border: 1px solid transparent !important;
    margin-bottom: 4px !important;
}

.nav-radio label:hover {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
}

.nav-radio label.selected {
    background-color: #EFF6FF !important;
    color: #1D4ED8 !important;
    font-weight: 600 !important;
    border-color: #BFDBFE !important;
}

/* 內容卡片通風格 */
.sf-card {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.02);
}

.sf-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    border-bottom: 1px solid #F1F5F9;
    padding-bottom: 10px;
}

.sf-card-title {
    font-size: 16px;
    font-weight: 700;
    color: #1E293B;
    margin: 0;
}

.sf-badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
}

.badge-primary { background: #DBEAFE; color: #1E40AF; }
.badge-warning { background: #FEF3C7; color: #92400E; }
.badge-success { background: #D1FAE5; color: #065F46; }
.badge-purple  { background: #EDE9FE; color: #5B21B6; }

/* 核心特色：考題分析強調卡片 */
.feature-exam-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    border-left: 4px solid #3B82F6;
    border-radius: 12px;
    border-top: 1px solid var(--sf-border);
    border-right: 1px solid var(--sf-border);
    border-bottom: 1px solid var(--sf-border);
    padding: 20px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
}

.feature-tag {
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
}

/* 列表行樣式 */
.task-row, .mistake-row {
    padding: 10px 12px;
    border-radius: 8px;
    background: #F8FAFC;
    margin-bottom: 8px;
    border: 1px solid #F1F5F9;
}

.exam-pill {
    padding: 8px 12px;
    border-radius: 8px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    margin-bottom: 8px;
}

/* ===== AI 學習助教：Professional Academic 多對話版面樣式 (Phase 1E-1) ===== */
.sf-assistant-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 16px;
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 10px;
    margin-bottom: 12px;
}

.sf-assistant-title-wrap {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
}

.sf-assistant-title {
    font-size: 18px;
    font-weight: 700;
    color: var(--sf-text-main);
    margin: 0;
    letter-spacing: -0.01em;
}

.sf-assistant-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: var(--sf-text-muted);
}

.sf-state-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid transparent;
}

.sf-state-pill-new {
    background: #EEF2FF;
    color: #3730A3;
    border-color: #C7D2FE;
}

.sf-state-pill-active {
    background: #EFF6FF;
    color: #1D4ED8;
    border-color: #BFDBFE;
}

.sf-state-pill-subject {
    background: #F1F5F9;
    color: #334155;
    border-color: #CBD5E1;
}

.sf-conv-stream {
    display: flex;
    flex-direction: column;
    gap: 14px;
}

.sf-welcome-card {
    padding: 28px 24px;
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 12px;
    text-align: left;
}

.sf-welcome-card h3 {
    margin: 0 0 8px 0;
    font-size: 16px;
    font-weight: 700;
    color: var(--sf-text-main);
}

.sf-welcome-card p {
    margin: 0 0 10px 0;
    font-size: 13.5px;
    color: var(--sf-text-muted);
    line-height: 1.65;
}

.sf-welcome-hints {
    margin: 8px 0 0 0;
    padding-left: 18px;
    font-size: 13px;
    color: #334155;
    line-height: 1.7;
}

.sf-turn-card {
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.sf-turn-user {
    padding: 12px 16px;
    background: #F8FAFC;
    border-bottom: 1px solid #E2E8F0;
}

.sf-turn-user-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.sf-turn-user-content {
    font-size: 14px;
    font-weight: 500;
    color: var(--sf-text-main);
    line-height: 1.65;
    word-break: break-word;
}

.sf-turn-assistant {
    padding: 14px 16px;
    background: #FFFFFF;
}

.sf-turn-assistant-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 10px;
}

.sf-meta-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 600;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    color: #334155;
}

.sf-meta-tag-cloud {
    background: #EFF6FF;
    color: #1D4ED8;
    border-color: #BFDBFE;
}

.sf-meta-tag-fallback {
    background: #F8FAFC;
    color: #475569;
    border-color: #CBD5E1;
}

.sf-meta-tag-warn {
    background: #FFFBEB;
    color: #92400E;
    border-color: #FDE68A;
}

.sf-turn-assistant-body {
    font-size: 14px;
    color: var(--sf-text-main);
    line-height: 1.75;
    word-break: break-word;
}

.sf-turn-sources {
    margin-top: 12px;
    border-top: 1px solid #F1F5F9;
    padding-top: 10px;
}

.sf-turn-sources summary {
    cursor: pointer;
    font-size: 12.5px;
    font-weight: 600;
    color: #334155;
    user-select: none;
    list-style: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 6px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
}

.sf-turn-sources summary:hover {
    background: #F1F5F9;
    color: #0F172A;
}

.sf-source-list {
    margin-top: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.sf-source-item {
    padding: 10px 12px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}

.sf-source-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--sf-text-main);
    margin-bottom: 4px;
}

.sf-source-loc {
    color: #1D4ED8;
    font-weight: 600;
}

.sf-source-id {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: #64748B;
}

.sf-source-snippet {
    font-size: 12.5px;
    color: #334155;
    line-height: 1.6;
}

.sf-source-empty {
    margin-top: 10px;
    font-size: 12px;
    color: #64748B;
}

.sf-turn-error-box {
    padding: 12px 14px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 8px;
    font-size: 13px;
    color: #991B1B;
    line-height: 1.6;
}

.sf-notice-bar {
    padding: 9px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    line-height: 1.5;
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    color: #334155;
}

.sf-notice-bar-info {
    background: #EFF6FF;
    border-color: #BFDBFE;
    color: #1E40AF;
}

.sf-notice-bar-warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}

.sf-notice-bar-ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
}

/* ===== AI 學習助教：歷史對話管理與封存唯讀樣式 (Phase 1E-2 Step 1) ===== */
.sf-state-pill-archived {
    background: #FEF3C7;
    color: #92400E;
    border-color: #FCD34D;
}

.sf-history-accordion {
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 10px;
    margin-bottom: 12px;
}

.sf-history-meta {
    font-size: 12px;
    color: var(--sf-text-muted);
    margin: 4px 0 8px 0;
}

.sf-history-radio .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
    max-height: 280px;
    overflow-y: auto;
    padding: 4px 2px;
}

.sf-history-radio label {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    padding: 8px 12px !important;
    border-radius: 8px !important;
    border: 1px solid #E2E8F0 !important;
    background: #F8FAFC !important;
    color: #1E293B !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    line-height: 1.45 !important;
    cursor: pointer !important;
    transition: background-color 0.12s ease, border-color 0.12s ease !important;
}

.sf-history-radio label:hover {
    background: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
}

.sf-history-radio label.selected {
    background: #EFF6FF !important;
    border-color: #93C5FD !important;
    color: #1D4ED8 !important;
    font-weight: 600 !important;
}

.sf-readonly-banner {
    padding: 10px 14px;
    border-radius: 8px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
    font-size: 13px;
    line-height: 1.55;
    margin-bottom: 6px;
}

/* ===== AI 學習助教：封存、還原與兩步軟刪除確認樣式 (Phase 1E-2 Step 2) ===== */
.sf-conv-actions-row {
    gap: 8px !important;
    align-items: center !important;
}

.sf-delete-confirm-bar {
    padding: 10px 14px;
    border-radius: 8px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    font-size: 13px;
    line-height: 1.5;
}

/* ===== AI 學習助教：右側浮動對話導覽與窄螢幕觸控目錄 (Phase 1E-3) ===== */
@media (min-width: 1081px) {
    .sf-ai-assistant-page {
        padding-right: 44px;
    }
}

.sf-turn-anchor {
    scroll-margin-top: 20px;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
}

.sf-turn-anchor.sf-turn-highlight {
    border-color: #93C5FD !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.14) !important;
}

.sf-conv-nav-root {
    position: relative;
}

/* 桌機版右側固定浮動細線導覽（參考 Linear / Notion / ChatGPT 極簡線條設計） */
.sf-conv-nav {
    position: fixed;
    right: 16px;
    top: 50%;
    transform: translateY(-50%);
    z-index: 40;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    padding: 10px 6px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(226, 232, 240, 0.9);
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
}

.sf-conv-nav-track {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 2px;
}

.sf-conv-nav-node {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    width: 28px;
    height: 16px;
    padding: 0 2px;
    text-decoration: none !important;
    cursor: pointer;
    outline: none;
}

.sf-conv-nav-tick {
    display: block;
    width: 12px;
    height: 2.5px;
    border-radius: 999px;
    background: #CBD5E1;
    transition: width 0.16s ease, height 0.16s ease, background-color 0.16s ease;
}

.sf-conv-nav-node:hover .sf-conv-nav-tick,
.sf-conv-nav-node:focus-visible .sf-conv-nav-tick {
    width: 20px;
    background: #64748B;
}

.sf-conv-nav-node.is-active .sf-conv-nav-tick {
    width: 24px;
    height: 3px;
    background: #2563EB;
}

.sf-conv-nav-tooltip {
    position: absolute;
    right: calc(100% + 12px);
    top: 50%;
    transform: translateY(-50%) translateX(4px);
    display: inline-flex;
    align-items: center;
    gap: 6px;
    max-width: 260px;
    padding: 5px 10px;
    border-radius: 7px;
    background: #0F172A;
    color: #F8FAFC;
    font-size: 12px;
    font-weight: 500;
    line-height: 1.4;
    white-space: nowrap;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transition: opacity 0.14s ease, transform 0.14s ease;
    z-index: 50;
}

.sf-conv-nav-tooltip-idx {
    color: #93C5FD;
    font-weight: 700;
    flex-shrink: 0;
}

.sf-conv-nav-tooltip-text {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.sf-conv-nav-node:hover .sf-conv-nav-tooltip,
.sf-conv-nav-node:focus-visible .sf-conv-nav-tooltip {
    opacity: 1;
    visibility: visible;
    transform: translateY(-50%) translateX(0);
}

/* 手機／窄螢幕觸控式問題目錄：平時於桌機隱藏，窄螢幕切換為不遮擋正文的流內收合條 */
.sf-conv-nav-mobile {
    display: none;
    margin-bottom: 10px;
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 10px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}

.sf-conv-nav-mobile summary {
    list-style: none;
    cursor: pointer;
    user-select: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    min-height: 40px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    color: #1E293B;
}

.sf-conv-nav-mobile summary::-webkit-details-marker {
    display: none;
}

.sf-conv-nav-mobile-count {
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 2px 8px;
}

.sf-conv-nav-mobile-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
    max-height: 220px;
    overflow-y: auto;
    padding: 6px 10px 10px 10px;
    border-top: 1px solid #F1F5F9;
}

.sf-conv-nav-mobile-item {
    display: flex;
    align-items: center;
    gap: 8px;
    min-height: 38px;
    padding: 7px 10px;
    border-radius: 7px;
    text-decoration: none !important;
    font-size: 13px;
    color: #334155 !important;
    background: #F8FAFC;
    border: 1px solid transparent;
    transition: background-color 0.12s ease, border-color 0.12s ease;
}

.sf-conv-nav-mobile-item:hover {
    background: #F1F5F9;
    color: #0F172A !important;
}

.sf-conv-nav-mobile-item.is-active {
    background: #EFF6FF;
    border-color: #BFDBFE;
    color: #1D4ED8 !important;
    font-weight: 600;
}

.sf-conv-nav-mobile-idx {
    font-size: 11.5px;
    font-weight: 700;
    color: #3B82F6;
    flex-shrink: 0;
}

.sf-conv-nav-mobile-text {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

@media (max-width: 1080px) {
    .sf-conv-nav {
        display: none !important;
    }

    .sf-conv-nav-mobile {
        display: block;
        position: sticky;
        top: 8px;
        z-index: 20;
    }
}

/* ===== AI 學習助教：安全 Markdown 學術閱讀排版樣式 (Phase 1E-4A) ===== */
.sf-md-body {
    max-width: 74ch;
    font-size: 14.5px;
    color: var(--sf-text-main);
    line-height: 1.75;
    word-break: break-word;
}

.sf-md-body > :first-child {
    margin-top: 0 !important;
}

.sf-md-body > :last-child {
    margin-bottom: 0 !important;
}

.sf-md-h1 {
    font-size: 19px;
    font-weight: 700;
    color: #0F172A;
    margin: 18px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #E2E8F0;
    line-height: 1.35;
}

.sf-md-h2 {
    font-size: 16.5px;
    font-weight: 700;
    color: #0F172A;
    margin: 16px 0 8px 0;
    line-height: 1.4;
}

.sf-md-h3 {
    font-size: 15px;
    font-weight: 700;
    color: #1E293B;
    margin: 14px 0 6px 0;
    line-height: 1.45;
}

.sf-md-h4 {
    font-size: 14px;
    font-weight: 700;
    color: #334155;
    margin: 12px 0 4px 0;
    line-height: 1.45;
}

.sf-md-p {
    margin: 0 0 10px 0;
    line-height: 1.78;
    color: #1E293B;
}

.sf-md-ul,
.sf-md-ol {
    margin: 6px 0 12px 0;
    padding-left: 22px;
    color: #1E293B;
}

.sf-md-ul li,
.sf-md-ol li {
    margin-bottom: 5px;
    line-height: 1.7;
}

.sf-md-ul li:last-child,
.sf-md-ol li:last-child {
    margin-bottom: 0;
}

.sf-md-quote {
    margin: 10px 0 12px 0;
    padding: 8px 14px;
    border-left: 3px solid #6366F1;
    background: #F8FAFC;
    color: #334155;
    border-radius: 0 8px 8px 0;
    font-size: 13.8px;
    line-height: 1.7;
}

.sf-md-hr {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 14px 0;
}

.sf-md-inline-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 0.88em;
    padding: 1.5px 5px;
    border-radius: 5px;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    color: #0F172A;
}

.sf-md-code-block {
    margin: 10px 0 12px 0;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    overflow: hidden;
    background: #F8FAFC;
}

.sf-md-code-lang {
    padding: 4px 12px;
    background: #F1F5F9;
    border-bottom: 1px solid #E2E8F0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.sf-md-pre {
    margin: 0;
    padding: 12px 14px;
    overflow-x: auto;
    background: #F8FAFC;
    line-height: 1.55;
}

.sf-md-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 12.8px;
    color: #0F172A;
    white-space: pre;
    tab-size: 4;
}

.sf-md-link {
    color: #1D4ED8;
    text-decoration: underline;
    text-underline-offset: 2px;
    font-weight: 500;
}

.sf-md-link:hover {
    color: #1E40AF;
}

.sf-md-table-wrap {
    margin: 10px 0 14px 0;
    overflow-x: auto;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
}

.sf-md-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    line-height: 1.6;
    color: #1E293B;
}

.sf-md-table thead tr {
    background: #F8FAFC;
}

.sf-md-table th {
    padding: 8px 12px;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 1px solid #CBD5E1;
    border-right: 1px solid #E2E8F0;
    text-align: left;
}

.sf-md-table td {
    padding: 8px 12px;
    border-bottom: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    vertical-align: top;
}

.sf-md-table th:last-child,
.sf-md-table td:last-child {
    border-right: none;
}

.sf-md-table tbody tr:last-child td {
    border-bottom: none;
}

.sf-md-table tbody tr:nth-child(even) {
    background: #FAFBFD;
}

/* ===== AI 學習助教：首頁範例引導、AI 狀態列、收合設定與來源摘要 (Phase 1E-4B) ===== */
.sf-sample-prompts-wrap {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid #F1F5F9;
}

.sf-sample-prompts-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--sf-text-muted);
    margin-bottom: 6px;
}

.sf-sample-prompts-row {
    gap: 8px !important;
    flex-wrap: wrap !important;
}

.sf-sample-prompt-btn {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    text-align: left !important;
    border: 1px solid #E2E8F0 !important;
    background: #F8FAFC !important;
    color: #1E293B !important;
    border-radius: 8px !important;
}

.sf-sample-prompt-btn:hover {
    background: #EFF6FF !important;
    border-color: #BFDBFE !important;
    color: #1D4ED8 !important;
}

.sf-ai-status-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 8px;
    padding: 8px 12px;
    margin-bottom: 10px;
    border-radius: 8px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    font-size: 12px;
    color: #334155;
    line-height: 1.45;
}

.sf-status-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #334155;
}

.sf-status-pill-ready {
    background: #EFF6FF;
    border-color: #BFDBFE;
    color: #1D4ED8;
}

.sf-status-pill-warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}

.sf-status-pill-muted {
    background: #F1F5F9;
    border-color: #CBD5E1;
    color: #475569;
}

.sf-settings-accordion {
    background: #FFFFFF;
    border: 1px solid var(--sf-border);
    border-radius: 10px;
    margin-top: 4px;
}

.sf-source-basis {
    margin-top: 10px;
    padding: 8px 11px;
    border-radius: 8px;
    font-size: 12.2px;
    line-height: 1.5;
    border: 1px solid #E2E8F0;
    background: #F8FAFC;
    color: #475569;
}

.sf-source-basis-general {
    background: #F8FAFC;
    border-color: #E2E8F0;
    color: #475569;
}

.sf-source-summary-strip {
    margin-top: 12px;
    margin-bottom: 6px;
    padding: 9px 12px;
    border-radius: 8px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
}

.sf-source-summary-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #1E293B;
}

.sf-source-chip {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 6px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    font-size: 11.5px;
    color: #1E293B;
}

.sf-source-distinction-note {
    margin-top: 6px;
    font-size: 11.8px;
    color: #475569;
    line-height: 1.5;
}

/* Step 5A: AI 個人化練習頁面專用樣式（Professional Academic · 簡潔白灰深藍） */
.sf-practice-section-title {
    font-size: 13px;
    font-weight: 600;
    color: #1E293B;
    letter-spacing: 0.01em;
    margin: 4px 0 6px 0;
}

.sf-practice-meta-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 8px 12px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    font-size: 12.2px;
    color: #334155;
    line-height: 1.5;
}

.sf-practice-loading-banner {
    padding: 10px 14px;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
}

.sf-practice-citation-chip {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    margin: 2px 4px 2px 0;
    border-radius: 6px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    font-size: 11.8px;
    color: #1E293B;
}

/* ===== 教材重點筆記：網頁公式與直式分式排版 ===== */
.sf-doc-formula-math {
    font-family: "Cambria Math", "Times New Roman", "Noto Serif TC", Georgia, serif;
    font-size: 14.5px;
    font-weight: 600;
    color: #0F172A;
    letter-spacing: 0.01em;
}

.sf-frac {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 3px;
    line-height: 1.15;
}

.sf-frac-num {
    border-bottom: 1.2px solid #0F172A;
    padding: 0 4px 1px 4px;
    font-size: 0.9em;
}

.sf-frac-den {
    padding: 1px 4px 0 4px;
    font-size: 0.9em;
}

.sf-overline {
    text-decoration: overline;
}

/* 全站共用「回到頂部」浮動按鈕（低調學術風格，不影響既有版面與底部操作區） */
.sf-main-content {
    padding-bottom: 56px !important;
}

#sf-back-to-top {
    position: fixed !important;
    right: 20px !important;
    bottom: 20px !important;
    z-index: 60 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 6px !important;
    height: 36px !important;
    padding: 0 12px !important;
    border-radius: 8px !important;
    border: 1px solid #CBD5E1 !important;
    background: rgba(255, 255, 255, 0.94) !important;
    color: #1E293B !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    line-height: 1 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
    backdrop-filter: blur(6px) !important;
    cursor: pointer !important;
    opacity: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
    transform: translateY(8px) !important;
    transition: opacity 0.18s ease, transform 0.18s ease, border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease !important;
}

#sf-back-to-top.sf-back-to-top-visible {
    opacity: 1 !important;
    visibility: visible !important;
    pointer-events: auto !important;
    transform: translateY(0) !important;
}

#sf-back-to-top:hover {
    border-color: #0F766E !important;
    color: #0F766E !important;
    background: #FFFFFF !important;
}

#sf-back-to-top:focus-visible {
    outline: 2px solid #0F766E !important;
    outline-offset: 2px !important;
}

#sf-back-to-top .sf-btt-icon {
    font-size: 14px !important;
    line-height: 1 !important;
}

@media (max-width: 768px) {
    #sf-back-to-top {
        right: 14px !important;
        bottom: 16px !important;
        width: 36px !important;
        padding: 0 !important;
    }
    #sf-back-to-top .sf-btt-label {
        display: none !important;
    }
}

/* ===== 全站右上角固定通知鈴鐺與右側抽屜面板（方案 C） ===== */
.sf-notif-hidden-bridge {
    position: fixed !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
    clip: rect(0 0 0 0) !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
}

.sf-notif-bell-wrap {
    position: fixed !important;
    top: 14px !important;
    right: 20px !important;
    z-index: 70 !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: none !important;
    flex: 0 0 auto !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    overflow: visible !important;
}

.sf-notif-bell-wrap .prose,
.sf-notif-bell-wrap .html-container {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    width: auto !important;
    min-width: 0 !important;
}

.sf-notif-bell-btn {
    position: relative !important;
    width: 38px !important;
    height: 38px !important;
    min-width: 38px !important;
    min-height: 38px !important;
    padding: 0 !important;
    margin: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    border-radius: 8px !important;
    border: none !important;
    background: transparent !important;
    color: #334155 !important;
    cursor: pointer !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
}

.sf-notif-bell-btn:hover {
    background: rgba(15, 23, 42, 0.06) !important;
    color: #0F172A !important;
    border: none !important;
}

.sf-notif-bell-btn:focus-visible {
    outline: 2px solid #94A3B8 !important;
    outline-offset: 2px !important;
}

.sf-notif-badge {
    position: absolute !important;
    top: 3px !important;
    right: 3px !important;
    min-width: 17px !important;
    height: 17px !important;
    padding: 0 4px !important;
    border-radius: 999px !important;
    background: #DC2626 !important;
    color: #FFFFFF !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    line-height: 17px !important;
    text-align: center !important;
    box-sizing: border-box !important;
    border: 1.5px solid #F8FAFC !important;
    pointer-events: none !important;
}

.sf-notif-backdrop-wrap {
    position: fixed !important;
    inset: 0 !important;
    z-index: 75 !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

.sf-notif-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.28);
}

.sf-notif-drawer {
    position: fixed !important;
    top: 0 !important;
    right: 0 !important;
    bottom: 0 !important;
    width: 370px !important;
    max-width: 92vw !important;
    height: 100vh !important;
    z-index: 80 !important;
    background: #FFFFFF !important;
    border-left: 1px solid #E2E8F0 !important;
    box-shadow: -8px 0 24px rgba(15, 23, 42, 0.12) !important;
    padding: 16px !important;
    margin: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 10px !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}

.sf-notif-drawer-header {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 8px !important;
    padding-bottom: 10px !important;
    border-bottom: 1px solid #E2E8F0 !important;
    flex-shrink: 0 !important;
}

.sf-notif-drawer-header > *:first-child {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}

.sf-notif-drawer-header > *:last-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}

.sf-notif-drawer-title-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.sf-notif-drawer-title {
    font-size: 16px;
    font-weight: 700;
    color: #0F172A;
}

.sf-notif-unread-pill {
    font-size: 11.5px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    background: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
}

.sf-notif-unread-pill-zero {
    background: #F1F5F9;
    color: #475569;
    border-color: #E2E8F0;
}

.sf-notif-total-meta {
    font-size: 12px;
    color: #64748B;
}

#sf-notif-close-btn,
.sf-notif-close-btn {
    width: 34px !important;
    min-width: 34px !important;
    max-width: 34px !important;
    height: 34px !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    flex: 0 0 34px !important;
}

#sf-notif-close-btn button,
.sf-notif-close-btn button,
button#sf-notif-close-btn,
button.sf-notif-close-btn {
    width: 34px !important;
    min-width: 34px !important;
    max-width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    margin: 0 !important;
    border-radius: 999px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #475569 !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    cursor: pointer !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
}

#sf-notif-close-btn button:hover,
.sf-notif-close-btn button:hover,
button#sf-notif-close-btn:hover,
button.sf-notif-close-btn:hover {
    background: #F1F5F9 !important;
    color: #0F172A !important;
    border: none !important;
    box-shadow: none !important;
}

#sf-notif-close-btn button:focus-visible,
.sf-notif-close-btn button:focus-visible,
button#sf-notif-close-btn:focus-visible,
button.sf-notif-close-btn:focus-visible {
    outline: 2px solid #94A3B8 !important;
    outline-offset: 2px !important;
}

.sf-notif-drawer-toolbar {
    flex-shrink: 0 !important;
    justify-content: flex-end !important;
}

.sf-notif-mark-all-btn button,
button.sf-notif-mark-all-btn {
    width: auto !important;
    font-size: 12px !important;
    padding: 5px 10px !important;
    border-radius: 6px !important;
}

.sf-notif-list-scroll {
    flex: 1 1 auto !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    padding-right: 2px !important;
}

.sf-notif-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.sf-notif-item {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 10px 12px;
    background: #FFFFFF;
}

.sf-notif-item-unread {
    border-left: 3px solid #0F766E;
    background: #F8FAFC;
}

.sf-notif-item-read {
    opacity: 0.78;
}

.sf-notif-item-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 5px;
}

.sf-notif-type-badge {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
}

.sf-notif-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #0F766E;
}

.sf-notif-item-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.4;
    margin-bottom: 3px;
}

.sf-notif-item-msg {
    font-size: 12.5px;
    color: #334155;
    line-height: 1.5;
    margin-bottom: 6px;
}

.sf-notif-meta {
    font-size: 11.5px;
    color: #64748B;
    margin-bottom: 8px;
}

.sf-notif-item-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}

.sf-notif-act-btn {
    padding: 3px 8px;
    border-radius: 5px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #1E293B;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
}

.sf-notif-act-btn:hover {
    border-color: #0F766E;
    color: #0F766E;
}

.sf-notif-act-link {
    background: #F0FDFA;
    border-color: #99F6E4;
    color: #0F766E;
}

.sf-notif-act-muted {
    color: #64748B;
}

.sf-notif-empty {
    text-align: center;
    padding: 36px 16px;
    color: #64748B;
}

.sf-notif-empty-title {
    font-size: 14px;
    font-weight: 600;
    color: #334155;
    margin-bottom: 6px;
}

.sf-notif-empty-sub {
    font-size: 12.5px;
    line-height: 1.5;
}

@media (max-width: 959px) {
    .sf-notif-bell-wrap {
        top: 12px !important;
        right: 14px !important;
    }
    .sf-notif-drawer {
        width: 360px !important;
        max-width: 90vw !important;
    }
}

@media (max-width: 767px) {
    .sf-notif-bell-wrap {
        top: 10px !important;
        right: 12px !important;
    }
    .sf-notif-bell-btn {
        width: 36px;
        height: 36px;
    }
    .sf-notif-drawer {
        width: 100vw !important;
        max-width: 100vw !important;
    }
}

/* ===== 訪客資料保存右側浮動提醒（Fixed Slide-In Toast） ===== */
@keyframes sfGuestToastSlideIn {
    from {
        opacity: 0;
        transform: translateX(24px);
    }
    to {
        opacity: 1;
        transform: translateX(0);
    }
}

.sf-guest-save-reminder {
    position: fixed !important;
    right: 20px !important;
    bottom: 68px !important;
    width: 360px !important;
    max-width: calc(100vw - 40px) !important;
    z-index: 65 !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-left: 3px solid #1E293B !important;
    border-radius: 10px !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14) !important;
    padding: 14px 16px !important;
    margin: 0 !important;
    gap: 8px !important;
    box-sizing: border-box !important;
    animation: sfGuestToastSlideIn 0.22s ease-out both !important;
}

.sf-guest-reminder-body,
.sf-guest-reminder-body .prose {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.sf-guest-toast-content {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.sf-guest-toast-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.35;
}

.sf-guest-toast-text {
    font-size: 12.5px;
    color: #334155;
    line-height: 1.55;
}

.sf-guest-toast-login-btn {
    display: block;
    text-align: center;
    padding: 7px 12px;
    border-radius: 6px;
    background: #1E293B;
    color: #F8FAFC !important;
    text-decoration: none !important;
    font-size: 12.5px;
    font-weight: 600;
    border: 1px solid #334155;
    transition: background-color 0.15s ease;
}

.sf-guest-toast-login-btn:hover {
    background: #0F172A;
}

.sf-guest-reminder-footer {
    margin: 0 !important;
    padding: 0 !important;
    justify-content: flex-end !important;
}

.sf-guest-reminder-later-btn button,
button.sf-guest-reminder-later-btn {
    width: 100% !important;
    padding: 6px 10px !important;
    border-radius: 6px !important;
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    color: #475569 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}

.sf-guest-reminder-later-btn button:hover,
button.sf-guest-reminder-later-btn:hover {
    background: #F1F5F9 !important;
    color: #0F172A !important;
}

@media (max-width: 959px) {
    .sf-guest-save-reminder {
        right: 14px !important;
        bottom: 64px !important;
        width: 340px !important;
        max-width: calc(100vw - 28px) !important;
    }
}

@media (max-width: 767px) {
    .sf-guest-save-reminder {
        left: 12px !important;
        right: 12px !important;
        bottom: 62px !important;
        width: auto !important;
        max-width: calc(100vw - 24px) !important;
    }
}

/* ===== 個人設定：跨裝置推播通知面板 ===== */
.sf-push-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 14px;
}

.sf-push-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}

.sf-push-status-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
    font-size: 12.5px;
    color: #334155;
}

.sf-push-pill {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 999px;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #334155;
    font-size: 12px;
    font-weight: 600;
}

.sf-push-pill-ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
}

.sf-push-pill-warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}

.sf-push-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}

.sf-push-btn {
    padding: 6px 12px;
    border-radius: 7px;
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    color: #1E293B;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}

.sf-push-btn:hover {
    background: #E2E8F0;
    border-color: #94A3B8;
}

.sf-push-btn-primary {
    background: #1E293B;
    border-color: #1E293B;
    color: #FFFFFF;
}

.sf-push-btn-primary:hover {
    background: #0F172A;
    border-color: #0F172A;
}

.sf-push-btn-danger {
    color: #991B1B;
    border-color: #FECACA;
    background: #FEF2F2;
}

.sf-push-btn-danger:hover {
    background: #FEE2E2;
}

.sf-push-feedback {
    display: none;
    padding: 8px 12px;
    border-radius: 7px;
    border: 1px solid #CBD5E1;
    font-size: 12.5px;
    margin-bottom: 10px;
}

.sf-push-device-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.sf-push-device-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    padding: 10px 12px;
    border-radius: 8px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
}

.sf-push-device-title {
    font-size: 13px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 2px;
}

.sf-push-device-meta {
    font-size: 12px;
    color: #64748B;
}

.sf-push-device-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.sf-push-badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    margin-left: 6px;
}

.sf-push-badge-on {
    background: #ECFDF5;
    color: #065F46;
}

.sf-push-badge-off {
    background: #F1F5F9;
    color: #64748B;
}

.sf-push-empty {
    padding: 10px 12px;
    border-radius: 8px;
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    font-size: 12.5px;
    color: #64748B;
}
"""
