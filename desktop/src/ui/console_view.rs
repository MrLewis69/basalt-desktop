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
    /// A build is in progress: a re-entrant paint must not build a second
    /// view, and the caller must not hold a borrow across the build.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    building: bool,
    /// The webview is hidden because a menu popover sits over it: a GPUI-drawn
    /// menu would otherwise be covered by the native child window.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    hidden: bool,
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
            // A menu popover (e.g. the 2 MODELS dropdown) is GPUI-drawn and would
            // sit behind the native webview child window; hide the webview while
            // one is open so the menu shows over the console.
            let menu_hidden = s.modal.as_deref().is_some_and(|m| super::shell::is_menu(m));
            div().flex_1().min_h_0().w_full().child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, app| {
                        // Take short borrows only: build_as_child and set_bounds can
                        // trigger a re-entrant paint of this canvas, and holding a
                        // borrow across either would panic. Take the view out for
                        // set_bounds, and guard builds with `building` so a
                        // re-entrant paint does not build a second view.
                        let needs_load = match slot.try_borrow() {
                            Ok(state) => !state.building && state.key.as_ref() != Some(&key),
                            Err(_) => return,
                        };
                        if needs_load {
                            if let Ok(mut state) = slot.try_borrow_mut() {
                                state.view = None;
                                state.building = true;
                            } else {
                                return;
                            }
                            #[cfg(target_os = "macos")]
                            {
                                let origin = basalt_desktop::console::engine_origin(&key).unwrap_or_default();
                                match basalt_desktop::console::builder(&origin, &key)
                                    .with_bounds(rect(bounds))
                                    .build_as_child(window)
                                {
                                    Ok(view) => {
                                        if let Ok(mut state) = slot.try_borrow_mut() {
                                            state.key = Some(key);
                                            state.view = Some(view);
                                            state.building = false;
                                        }
                                    }
                                    Err(e) => {
                                        if let Ok(mut state) = slot.try_borrow_mut() {
                                            state.building = false;
                                        }
                                        window.defer(app, move |w, app| {
                                            let _ = weak.update(app, |ui, cx| {
                                                ui.s.error = format!("Unable to open the engine console. {e}");
                                                ui.sync(w, cx);
                                            });
                                        });
                                    }
                                }
                            }
                            #[cfg(target_os = "windows")]
                            {
                                // Build the webview from a foreground task, not inline:
                                // wry's WebView2 creation blocks on a nested Win32 message
                                // pump (webview2-com's wait_with_pump). Pumping inside a
                                // frame draw re-enters the window procedure, and a queued
                                // foreground task would dispatch through AsyncApp::update
                                // while the frame loop still holds the App borrow — a
                                // double borrow_mut panic. The task runs with no borrow
                                // held, so the pump is safe there.
                                let Some(hwnd) = super::webview_build::window_hwnd(window) else {
                                    if let Ok(mut state) = slot.try_borrow_mut() {
                                        state.building = false;
                                    }
                                    return;
                                };
                                let origin = basalt_desktop::console::engine_origin(&key).unwrap_or_default();
                                let url = key.clone();
                                let mut cx_async = app.to_async();
                                let weak_build = weak.clone();
                                // The paint closure still uses `slot` after the spawn
                                // (to toggle visibility), so the task gets its own
                                // reference instead of moving the closure's.
                                let slot_task = slot.clone();
                                // Detach: dropping the Task handle would cancel the
                                // future; detach runs it to completion on the main thread.
                                app.foreground_executor().spawn(async move {
                                    if !super::webview_build::hwnd_alive(hwnd) {
                                        // The window went away while the build was queued.
                                        if let Ok(mut state) = slot_task.try_borrow_mut() {
                                            state.building = false;
                                        }
                                        return;
                                    }
                                    match basalt_desktop::console::builder(&origin, &url)
                                        .with_bounds(rect(bounds))
                                        .build_as_child(&super::webview_build::HwndParent(hwnd))
                                    {
                                        Ok(view) => {
                                            // Keep the view only while the pane still shows it.
                                            let keep = weak_build
                                                .update(&mut cx_async, |ui, _| active(&ui.s))
                                                .unwrap_or(false);
                                            if keep {
                                                if let Ok(mut state) = slot_task.try_borrow_mut() {
                                                    state.key = Some(url);
                                                    state.view = Some(view);
                                                    state.building = false;
                                                }
                                            }
                                            // Otherwise the pane went inactive mid-build; drop the view.
                                        }
                                        Err(e) => {
                                            if let Ok(mut state) = slot_task.try_borrow_mut() {
                                                state.building = false;
                                            }
                                            let _ = weak_build.update_in(&mut cx_async, |ui, w, cx| {
                                                ui.s.error = format!("Unable to open the engine console. {e}");
                                                ui.sync(w, cx);
                                            });
                                        }
                                    }
                                    cx_async.refresh();
                                })
                                .detach();
                            }
                        } else {
                            let taken = match slot.try_borrow_mut() {
                                Ok(mut state) => state.view.take(),
                                Err(_) => None,
                            };
                            if let Some(view) = taken {
                                let _ = view.set_bounds(rect(bounds));
                                if let Ok(mut state) = slot.try_borrow_mut() {
                                    state.view = Some(view);
                                }
                            }
                        }
                        // Keep the webview hidden while a menu popover sits over it,
                        // so the GPUI-drawn menu is not covered by the native child
                        // window. Toggle only when the desired visibility changes.
                        if let Ok(mut state) = slot.try_borrow_mut() {
                            if let Some(view) = &state.view {
                                if state.hidden != menu_hidden {
                                    let _ = view.set_visible(!menu_hidden);
                                    state.hidden = menu_hidden;
                                }
                            }
                        }
                    },
                )
                .size_full(),
            )
        }
    }
}
