/* StudyFlow Service Worker — Web Push 推播接收與點擊聚焦（階段 2）
 * 注意：絕不在推播內容中輸出教材全文、API Key 或敏感個人資料。
 */

self.addEventListener("install", function () {
    self.skipWaiting();
});

self.addEventListener("activate", function (event) {
    event.waitUntil(self.clients.claim());
});

self.addEventListener("push", function (event) {
    var data = {};
    if (event.data) {
        try {
            data = event.data.json();
        } catch (e) {
            data = { title: "StudyFlow 學習提醒", body: event.data.text() || "" };
        }
    }
    var title = (data && data.title) ? String(data.title) : "StudyFlow 學習提醒";
    var body = (data && data.body) ? String(data.body) : "您有新的讀書計畫或考試提醒，點擊查看詳情。";
    var tag = (data && data.notification_id) ? String(data.notification_id) : "studyflow-notification";

    var options = {
        body: body,
        tag: tag,
        renotify: false,
        data: {
            url: "/",
            target_page: (data && data.target_page) ? String(data.target_page) : "",
        },
    };

    event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener("notificationclick", function (event) {
    event.notification.close();
    var targetUrl = (event.notification && event.notification.data && event.notification.data.url) || "/";
    event.waitUntil(
        self.clients.matchAll({ type: "window", includeUncontrolled: true }).then(function (clientList) {
            for (var i = 0; i < clientList.length; i++) {
                var client = clientList[i];
                if ("focus" in client) {
                    return client.focus();
                }
            }
            if (self.clients.openWindow) {
                return self.clients.openWindow(targetUrl);
            }
            return undefined;
        })
    );
});
