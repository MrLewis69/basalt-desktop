// The embedded web console pane. Mirrors ui/preview.rs: a canvas reserves the
// region, the webview is built as a child of the window, and its bounds follow
// the pane on every draw. Available wherever wry is (macOS WKWebView, Windows
// WebView2); on Linux the pane stays a placeholder.
use super::*;
use std::{cell::RefCell, rc::Rc};
#[cfg(any(target_os = "macos", target_os = "windows"))]
use wry::{
    Rect, WebView,
    dpi::{LogicalPosition, LogicalSize},
};

#[derive(Default)]
pub struct Console {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    view: Option<WebView>,
    /// The URL the current view was loaded with; a change reloads it.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    key: Option<String>,
}
pub type Slot = Rc<RefCell<Console>>;

/// Whether the pane shows the live console: the Engine page, the Console tab,
/// no modal over it, and the engine running with a console URL.
pub(super) fn active(s: &State) -> bool {
    // A menu popover (e.g. the 2 MODELS dropdown) sits over the console;
    // only a dialog modal should hide it.
    s.page == Page::Engine
        && s.tab() == ServerTab::Console
        && s.modal.as_deref().is_none_or(|m| super::shell::is_menu(m))
}

/// The engine's console URL for the state, when the engine is running.
pub fn url(s: &State) -> Option<String> {
    basalt_desktop::console::console_url(&s.server)
}

fn rect(bounds: Bounds<Pixels>) -> Rect {
    Rect {
        position: LogicalPosition::new(f64::from(bounds.origin.x), f64::from(bounds.origin.y)).into(),
        size: LogicalSize::new(f64::from(bounds.size.width), f64::from(bounds.size.height)).into(),
    }
}

impl Desktop {
    /// Drop the webview when the pane is not shown, so the runtime is not leaked.
    pub fn reconcile_console(&self) {
        if !active(&self.s) {
            *self.console.borrow_mut() = Console::default();
        }
    }

    pub fn console_area(&self, cx: &Cx) -> Div {
        let slot = self.console.clone();
        let weak = cx.weak_entity();
        let s = &self.s;
        if !active(s) {
            return label("Preparing console…", 14., shell::SOFT).flex_1();
        }
        let Some(url) = url(s) else {
            // Engine not running: a placeholder that points at the Engine page.
            let message = match s.server["state"].as_str() {
                Some("starting") => "Starting the engine…",
                Some("failed") => "The engine failed to start. Check the Engine page.",
                _ => "The engine is not running. Start it on the Engine page.",
            };
            return div()
                .flex_1()
                .min_h_0()
                .items_center()
                .justify_center()
                .child(label(message, 14., shell::SOFT).text_center().px(px(20.)));
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            let _ = (slot, weak, url);
            return div().flex_1().min_h_0().items_center().justify_center().child(
                label("The embedded console needs a webview, which this build does not carry.", 14., shell::SOFT)
                    .text_center()
                    .px(px(20.)),
            );
        }
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let key = url.clone();
            div().flex_1().min_h_0().w_full().child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, app| {
                        // Take short borrows only: build_as_child can trigger a re-entrant paint of
                        // this canvas, and holding a borrow across it would panic.
                        let needs_load = slot.borrow().key.as_ref() != Some(&key);
                        if needs_load {
                            slot.borrow_mut().view = None;
                            let origin = basalt_desktop::console::engine_origin(&key).unwrap_or_default();
                            match basalt_desktop::console::builder(&origin, &key)
                                .with_bounds(rect(bounds))
                                .build_as_child(window)
                            {
                                Ok(view) => {
                                    let mut state = slot.borrow_mut();
                                    state.key = Some(key);
                                    state.view = Some(view);
                                }
                                Err(e) => {
                                    window.defer(app, move |w, app| {
                                        let _ = weak.update(app, |ui, cx| {
                                            ui.s.error = format!("Unable to open the engine console. {e}");
                                            ui.sync(w, cx);
                                        });
                                    });
                                }
                            }
                        } else if let Some(view) = &slot.borrow().view {
                            let _ = view.set_bounds(rect(bounds));
                        }
                    },
                )
                .size_full(),
            )
        }
    }
}
