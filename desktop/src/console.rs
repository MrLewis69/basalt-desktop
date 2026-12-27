// The engine's web console, hosted live from the engine's own address.
// Nothing is copied or reimplemented here: the webview points at the engine's
// URL so the console stays exact and version-synced with the engine that
// serves it. Navigation is allowed only to that origin, and devtools stay off
// in release builds.
//
// The URL comes from the Manager's server state (`GET /m/v1/server` ->
// `{state, port, pid, engine, health, error, command}`, see docs/protocol.md):
// `port` is the API port, and the console is served on the same port unless the
// engine was started with `--web-port`, which the Manager reports on `command`.

/// The engine's console URL, or None while the engine is not running.
pub fn console_url(server: &serde_json::Value) -> Option<String> {
    if server["state"] != "running" {
        return None;
    }
    let port = server["port"].as_u64()?;
    let web_port = web_port_from_command(&server["command"]);
    let host = "127.0.0.1";
    Some(format!("http://{host}:{}/", web_port.unwrap_or(port)))
}

/// The port from a `--web-port N` argument, when present. The Manager reports
/// `command` as an argv array (`Vec<String>`), not a string, so both forms
/// are accepted.
fn web_port_from_command(command: &serde_json::Value) -> Option<u64> {
    let args: Vec<&str> = match command {
        serde_json::Value::Array(items) => items.iter().filter_map(|v| v.as_str()).collect(),
        serde_json::Value::String(s) => s.split_whitespace().collect(),
        _ => return None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if *arg == "--web-port" {
            return it.next().and_then(|v| v.parse().ok());
        }
        if let Some(value) = arg.strip_prefix("--web-port=") {
            return value.parse().ok();
        }
    }
    None
}

/// The origin of a console URL, e.g. `http://127.0.0.1:8080`.
/// Parsed by hand: the app has no URL crate, and the console URL is always a
/// plain `http://host:port` built by the app itself.
pub fn engine_origin(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let host_port = rest.split(['/', '?', '#']).next()?;
    if host_port.is_empty() {
        return None;
    }
    let (host, port) = match host_port.rsplit_once(':') {
        Some((host, port)) => {
            let port = port.parse::<u16>().ok()?;
            (host, Some(port))
        }
        None => (host_port, None),
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    let mut origin = format!("{scheme}://{host}");
    if let Some(port) = port {
        origin.push(':');
        origin.push_str(&port.to_string());
    }
    Some(origin)
}

/// True when a navigation target stays on the engine origin.
pub fn allowed(url: &str, origin: &str) -> bool {
    if url.is_empty() {
        return true;
    }
    url == origin || url.starts_with(&format!("{origin}/"))
}

/// The webview that hosts the console. Available wherever wry is: macOS
/// (WKWebView) and Windows (WebView2). On Linux the pane stays a placeholder.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub fn builder(origin: &str, url: &str) -> wry::WebViewBuilder<'static> {
    let origin = origin.to_owned();
    let url = url.to_owned();
    wry::WebViewBuilder::new()
        .with_url(url)
        .with_devtools(cfg!(debug_assertions))
        .with_autoplay(false)
        .with_back_forward_navigation_gestures(false)
        .with_navigation_handler(move |target| allowed(&target, &origin))
        .with_new_window_req_handler(|_, _| wry::NewWindowResponse::Deny)
        .with_download_started_handler(|_, _| false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_console_url_follows_the_manager_server_state() {
        let server = json!({"state": "running", "port": 8080});
        assert_eq!(console_url(&server).as_deref(), Some("http://127.0.0.1:8080/"));
        let stopped = json!({"state": "stopped", "port": 8080});
        assert_eq!(console_url(&stopped), None);
        let starting = json!({"state": "starting", "port": 8080});
        assert_eq!(console_url(&starting), None);
        let no_port = json!({"state": "running"});
        assert_eq!(console_url(&no_port), None);
    }

    #[test]
    fn web_port_splits_the_console_from_the_api() {
        let server = json!({"state": "running", "port": 8080, "command": ["serve", "--web-port", "9090"]});
        assert_eq!(console_url(&server).as_deref(), Some("http://127.0.0.1:9090/"));
        let server = json!({"state": "running", "port": 8080, "command": ["serve", "--web-port=9091", "--gpu", "0"]});
        assert_eq!(console_url(&server).as_deref(), Some("http://127.0.0.1:9091/"));
        let server = json!({"state": "running", "port": 8080, "command": ["serve", "--gpu", "0"]});
        assert_eq!(console_url(&server).as_deref(), Some("http://127.0.0.1:8080/"));
        let server = json!({"state": "running", "port": 8080, "command": ["serve"]});
        assert_eq!(console_url(&server).as_deref(), Some("http://127.0.0.1:8080/"));
    }

    #[test]
    fn origin_normalises_scheme_host_and_port() {
        assert_eq!(engine_origin("http://127.0.0.1:8080/").as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(engine_origin("http://localhost:8080").as_deref(), Some("http://localhost:8080"));
        assert_eq!(engine_origin("HTTP://127.0.0.1.:8080").as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(engine_origin("http://127.0.0.1").as_deref(), Some("http://127.0.0.1"));
        assert_eq!(engine_origin("http://127.0.0.1:8080/api-monitor").as_deref(), Some("http://127.0.0.1:8080"));
    }

    #[test]
    fn non_http_schemes_and_garbage_are_rejected() {
        assert_eq!(engine_origin("file:///C:/web/index.html"), None);
        assert_eq!(engine_origin("ftp://127.0.0.1:8080"), None);
        assert_eq!(engine_origin("http://"), None);
        assert_eq!(engine_origin("http://127.0.0.1:notaport"), None);
        assert_eq!(engine_origin("https://example.com:8080").as_deref(), Some("https://example.com:8080"));
    }

    #[test]
    fn only_the_engine_origin_is_allowed() {
        let origin = "http://127.0.0.1:8080";
        assert!(allowed("", origin));
        assert!(allowed("http://127.0.0.1:8080/", origin));
        assert!(allowed("http://127.0.0.1:8080/api-monitor", origin));
        assert!(allowed("http://127.0.0.1:8080/api/state/stream", origin));
        assert!(!allowed("http://evil.com", origin));
        assert!(!allowed("http://127.0.0.1:8081", origin));
        assert!(!allowed("http://127.0.0.1:8080.evil.com", origin));
        assert!(!allowed("file:///C:/web/index.html", origin));
        assert!(!allowed("https://127.0.0.1:8080", origin));
    }
}
