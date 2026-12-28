use super::*;
use std::{cell::RefCell, rc::Rc};
use wry::{
    Rect, WebView,
    dpi::{LogicalPosition, LogicalSize},
};
#[derive(Default)]
pub struct Preview {
    view: Option<WebView>,
    key: Option<u64>,
    /// A build is in progress: a re-entrant paint must not build a second
    /// view, and the caller must not hold a borrow across the build.
    building: bool,
}
pub type Slot = Rc<RefCell<Preview>>;
fn active(s: &State) -> bool {
    s.page == Page::Chat
        && s.panel == Panel::Files
        && matches!(s.modal.as_deref(), None | Some("chat-options"))
        && s.data("preview-html").is_string()
        && !s.data("viewer")["too_large"].as_bool().unwrap_or(false)
        && html(s)
        && s.data("view-source") != true
}
pub fn html(s: &State) -> bool {
    basalt_desktop::html::page(s.field("view-path"))
}
fn rect(bounds: Bounds<Pixels>) -> Rect {
    Rect {
        position: LogicalPosition::new(f64::from(bounds.origin.x), f64::from(bounds.origin.y)).into(),
        size: LogicalSize::new(f64::from(bounds.size.width), f64::from(bounds.size.height)).into(),
    }
}
impl Desktop {
    pub fn reconcile_preview(&self) {
        if !active(&self.s) {
            *self.preview.borrow_mut() = Preview::default();
        }
    }
    pub fn preview_area(&self, cx: &Cx) -> Div {
        let slot = self.preview.clone();
        let weak = cx.weak_entity();
        let key = self.s.project.preview_generation;
        let needs_load = slot.borrow().key.as_ref() != Some(&key);
        let body = needs_load.then(|| text(self.s.data("preview-html")).to_owned());
        if !active(&self.s) {
            return label("Preparing preview…", 14., shell::SOFT).flex_1();
        }
        div().flex_1().min_h_0().w_full().child(
            canvas(
                |_, _, _| (),
                move |bounds, _, window, app| {
                    // Take short borrows only: build_as_child, load_html and
                    // set_bounds can trigger a re-entrant paint of this canvas,
                    // and holding a borrow across any of them would panic.
                    // Take the view out for the wry calls, and guard builds
                    // with `building` so a re-entrant paint does not build a
                    // second view.
                    if let Some(body) = body {
                        // A view already exists and no build is in flight: swap
                        // the page in place, so the page before it stays in view
                        // until the new one draws, instead of tearing the view
                        // down and building a second one.
                        let reusable = match slot.try_borrow() {
                            Ok(state) => !state.building && state.view.is_some(),
                            Err(_) => false,
                        };
                        if reusable {
                            let taken = match slot.try_borrow_mut() {
                                Ok(mut state) => state.view.take(),
                                Err(_) => None,
                            };
                            if let Some(view) = taken {
                                let result = view
                                    .load_html(&basalt_desktop::web_preview::document(&body))
                                    .and_then(|()| view.set_bounds(rect(bounds)));
                                if let Ok(mut state) = slot.try_borrow_mut() {
                                    state.view = Some(view);
                                    if result.is_ok() {
                                        state.key = Some(key);
                                    }
                                }
                                if let Err(e) = result {
                                    window.defer(app, move |w, app| {
                                        let _ = weak.update(app, |ui, cx| {
                                            ui.s.error = format!("Unable to open the HTML preview. {e}");
                                            ui.s.cache.insert("view-source".into(), json!(true));
                                            ui.sync(w, cx);
                                        });
                                    });
                                }
                            }
                            return;
                        }
                        if let Ok(mut state) = slot.try_borrow_mut() {
                            if state.building {
                                return;
                            }
                            state.view = None;
                            state.building = true;
                        } else {
                            return;
                        }
                        match basalt_desktop::web_preview::builder(&body)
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
                                        ui.s.error = format!("Unable to open the HTML preview. {e}");
                                        ui.s.cache.insert("view-source".into(), json!(true));
                                        ui.sync(w, cx);
                                    });
                                });
                            }
                        }
                    } else {
                        let taken = match slot.try_borrow_mut() {
                            Ok(mut state) => state.view.take(),
                            Err(_) => None,
                        };
                        if let Some(view) = taken {
                            let result = view.set_bounds(rect(bounds));
                            if let Ok(mut state) = slot.try_borrow_mut() {
                                state.view = Some(view);
                            }
                            if let Err(e) = result {
                                window.defer(app, move |w, app| {
                                    let _ = weak.update(app, |ui, cx| {
                                        ui.s.error = format!("Unable to open the HTML preview. {e}");
                                        ui.s.cache.insert("view-source".into(), json!(true));
                                        ui.sync(w, cx);
                                    });
                                });
                            }
                        }
                    }
                },
            )
            .size_full(),
        )
    }
}
