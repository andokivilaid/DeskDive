//! Both native windows and the in-memory preview use premultiplied RGBA.

use cosmic_text::{
    Align, Attrs, Buffer, Color, Ellipsize, EllipsizeHeightLimit, FontSystem, Metrics, Shaping,
    SwashCache, Weight, Wrap,
};
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};

use super::*;
use crate::ui_copy::*;

const INK: Color = Color::rgb(244, 241, 234);
const MUTED: Color = Color::rgb(156, 160, 168);
const ACCENT: Color = Color::rgb(217, 78, 40);
const GLASS_GLOW: Color = Color::rgb(125, 211, 252);
const GLASS_LINE: Color = Color::rgb(240, 249, 255);
const SOFT_SHADOW: Color = Color::rgb(15, 23, 42);
const DARK: Color = Color::rgba(20, 21, 24, 248);
const RIM: Color = Color::rgba(47, 50, 56, 220);
const WHITE: Color = Color::rgb(255, 255, 255);

pub struct RenderedScene {
    pub canvas: Pixmap,
    pub pill: Pixmap,
    pub layout: PillLayout,
}

pub(super) struct Renderer {
    fonts: FontSystem,
    cache: SwashCache,
}

fn paint(color: Color) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(color.r(), color.g(), color.b(), color.a());
    paint
}

fn stroke(pixels: &mut Pixmap, path: &Path, color: Color, width: f32) {
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixels.stroke_path(path, &paint(color), &stroke, Transform::identity(), None);
}

fn outline(canvas: &mut Pixmap, path: &Path) {
    stroke(canvas, path, alpha(SOFT_SHADOW, 0.28), 3.4);
    stroke(canvas, path, alpha(GLASS_GLOW, 0.45), 2.4);
    stroke(canvas, path, alpha(GLASS_LINE, 0.92), 1.5);
}

fn fill(pixels: &mut Pixmap, path: &Path, color: Color) {
    pixels.fill_path(
        path,
        &paint(color),
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

fn rounded(b: Rect, radius: f32) -> Option<Path> {
    let (x, y, w, h) = (b.x as f32, b.y as f32, b.width as f32, b.height as f32);
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = radius.min(w.min(h) * 0.5);
    let mut p = PathBuilder::new();
    p.move_to(x + r, y);
    p.line_to(x + w - r, y);
    p.quad_to(x + w, y, x + w, y + r);
    p.line_to(x + w, y + h - r);
    p.quad_to(x + w, y + h, x + w - r, y + h);
    p.line_to(x + r, y + h);
    p.quad_to(x, y + h, x, y + h - r);
    p.line_to(x, y + r);
    p.quad_to(x, y, x + r, y);
    p.close();
    p.finish()
}

fn inset(b: Rect, dx: u32, dy: u32) -> Rect {
    Rect {
        x: b.x.saturating_add_unsigned(dx),
        y: b.y.saturating_add_unsigned(dy),
        width: b.width.saturating_sub(2 * dx),
        height: b.height.saturating_sub(2 * dy),
    }
}

fn raster(bounds: Rect) -> Result<Pixmap, OverlayError> {
    Pixmap::new(bounds.width, bounds.height)
        .ok_or_else(|| OverlayError::Backend(format!("pixmap {bounds:?}")))
}

fn arrow(a: (f32, f32), b: (f32, f32)) -> Option<Path> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy);
    if len < 1.0 {
        return PathBuilder::from_circle(a.0, a.1, 2.0);
    }
    let (ux, uy) = (dx / len, dy / len);
    let head = (0.42 * len).min(18.0);
    let mut p = PathBuilder::new();
    p.move_to(a.0, a.1);
    p.line_to(b.0, b.1);
    for side in [-0.55, 0.55] {
        p.move_to(b.0, b.1);
        p.line_to(b.0 - head * (ux + side * uy), b.1 - head * (uy - side * ux));
    }
    p.finish()
}

/// Exact equivalent of `(v + 127) / 255` for all `v` in `0..=65_025` without division.
#[inline]
fn div255(v: u32) -> u8 {
    let t = v + 128;
    ((t + (t >> 8)) >> 8) as u8
}

impl Renderer {
    pub(super) fn new() -> Self {
        Self {
            fonts: FontSystem::new(),
            cache: SwashCache::new(),
        }
    }

    /// Source-over compositing into the premultiplied tiny-skia byte buffer.
    fn text(
        &mut self,
        pixels: &mut Pixmap,
        b: Rect,
        text: &str,
        color: Color,
        style: (f32, Weight, Align),
        editing: bool,
    ) -> i32 {
        if b.width == 0 || b.height == 0 || text.is_empty() {
            return 0;
        }
        let (size, weight, align) = style;
        let mut buffer = Buffer::new_empty(Metrics::new(size, b.height as f32));
        buffer.set_size(Some(b.width as f32), Some(b.height as f32));
        buffer.set_wrap(Wrap::None);
        let limit = EllipsizeHeightLimit::Lines(1);
        buffer.set_ellipsize(if editing {
            Ellipsize::Start(limit)
        } else {
            Ellipsize::End(limit)
        });
        buffer.set_text(
            text.lines().next().unwrap_or_default(),
            &Attrs::new().weight(weight),
            Shaping::Advanced,
            Some(align),
        );
        buffer.shape_until_scroll(&mut self.fonts, false);
        let width = buffer
            .layout_runs()
            .next()
            .map_or(0, |r| r.line_w.ceil() as i32);
        let (pw, ph) = (pixels.width() as i32, pixels.height() as i32);
        let (bw, bh) = (b.width as i32, b.height as i32);
        let stride = pw as usize;
        let dst = pixels.data_mut();
        buffer.draw(&mut self.fonts, &mut self.cache, color, |x, y, w, h, c| {
            let alpha = u32::from(c.a());
            if alpha == 0 {
                return;
            }
            let x0 = x.max(0).max(-b.x);
            let x1 = (x + w as i32).min(bw).min(pw - b.x);
            let y0 = y.max(0).max(-b.y);
            let y1 = (y + h as i32).min(bh).min(ph - b.y);
            if x0 >= x1 || y0 >= y1 {
                return;
            }
            let (sr, sg, sb) = (c.r(), c.g(), c.b());
            if alpha == 255 {
                let solid = [sr, sg, sb, 255];
                for py in y0..y1 {
                    let row = (b.y + py) as usize * stride;
                    for px in x0..x1 {
                        let i = 4 * (row + (b.x + px) as usize);
                        dst[i..i + 4].copy_from_slice(&solid);
                    }
                }
                return;
            }
            let inv = 255 - alpha;
            let (ra, ga, ba, aa) = (
                u32::from(sr) * alpha,
                u32::from(sg) * alpha,
                u32::from(sb) * alpha,
                255 * alpha,
            );
            for py in y0..y1 {
                let row = (b.y + py) as usize * stride;
                for px in x0..x1 {
                    let i = 4 * (row + (b.x + px) as usize);
                    dst[i] = div255(ra + u32::from(dst[i]) * inv);
                    dst[i + 1] = div255(ga + u32::from(dst[i + 1]) * inv);
                    dst[i + 2] = div255(ba + u32::from(dst[i + 2]) * inv);
                    dst[i + 3] = div255(aa + u32::from(dst[i + 3]) * inv);
                }
            }
        });
        width
    }

    pub(super) fn render(
        &mut self,
        scene: &Scene,
        workspace: Rect,
        dock: Rect,
        command: &str,
        top_offset: u32,
    ) -> Result<RenderedScene, OverlayError> {
        let layout = PillLayout::with_top_offset(scene, dock, top_offset);
        let canvas = self.annotations(scene, workspace)?;
        let pill = self.pill(&scene.pill, &layout, command, None)?;
        Ok(RenderedScene {
            canvas,
            pill,
            layout,
        })
    }

    pub(super) fn annotations(
        &mut self,
        scene: &Scene,
        workspace: Rect,
    ) -> Result<Pixmap, OverlayError> {
        let mut canvas = raster(workspace)?;
        self.draw_annotations(&mut canvas, scene, workspace)?;
        Ok(canvas)
    }

    pub(super) fn draw_annotations(
        &mut self,
        canvas: &mut Pixmap,
        scene: &Scene,
        workspace: Rect,
    ) -> Result<(), OverlayError> {
        // Annotation sizes and coordinates are physical desktop pixels.
        let pos = |p: NormPoint| -> Result<_, OverlayError> {
            let (x, y) = p
                .to_pixel(scene.bounds)
                .map_err(|e| OverlayError::Backend(e.to_string()))?;
            Ok((
                (i64::from(x) - i64::from(workspace.x)) as f32 + 0.5,
                (i64::from(y) - i64::from(workspace.y)) as f32 + 0.5,
            ))
        };
        for shape in &scene.shapes {
            let path = match shape {
                OverlayShape::Circle { center, radius_px } => {
                    let (x, y) = pos(*center)?;
                    if !radius_px.is_finite() || *radius_px <= 0.0 {
                        return Err(OverlayError::Backend(format!("radius_px {radius_px}")));
                    }
                    PathBuilder::from_circle(x, y, *radius_px as f32)
                }
                OverlayShape::Box { bounds } => rounded(
                    Rect {
                        x: bounds.x.saturating_sub(workspace.x),
                        y: bounds.y.saturating_sub(workspace.y),
                        ..*bounds
                    },
                    6.0,
                ),
                OverlayShape::Arrow { from, to } => arrow(pos(*from)?, pos(*to)?),
                OverlayShape::Label { at, text } => {
                    let (x, y) = pos(*at)?;
                    let width =
                        (text.chars().count().min(40) as u32 * 10 + 24).min(workspace.width);
                    let b = Rect {
                        x: (x as i32).min((workspace.width - width) as i32),
                        y: (y as i32).min(workspace.height.saturating_sub(32) as i32),
                        width,
                        height: 32,
                    };
                    if let Some(bg) = rounded(b, 8.0) {
                        fill(canvas, &bg, DARK);
                        outline(canvas, &bg);
                        self.text(
                            canvas,
                            inset(b, 8, 0),
                            text,
                            INK,
                            (14.0, Weight::SEMIBOLD, Align::Center),
                            false,
                        );
                    }
                    continue;
                }
            }
            .ok_or_else(|| OverlayError::Backend("annotation path".into()))?;
            outline(canvas, &path);
        }
        Ok(())
    }

    pub(super) fn pill(
        &mut self,
        state: &PillState,
        layout: &PillLayout,
        command: &str,
        phase: Option<HudPhase>,
    ) -> Result<Pixmap, OverlayError> {
        let s = layout.scale;
        let px = |n: f32| (s * n).round() as u32;
        let mut p = raster(layout.bounds)?;
        let b = Rect {
            x: 0,
            y: 0,
            ..layout.bounds
        };
        if let Some(bg) = rounded(inset(b, px(1.), px(1.)), 23.0 * s) {
            fill(&mut p, &bg, DARK);
            stroke(&mut p, &bg, RIM, 1.25 * s);
        }
        let orb = match state {
            PillState::Running => Color::rgb(34, 197, 94),
            PillState::Listening | PillState::Editing => ACCENT,
            PillState::Reviewing(_) | PillState::Paused => Color::rgb(229, 154, 43),
            PillState::Ready => Color::rgb(214, 211, 203),
            PillState::Terminated => Color::rgb(113, 117, 126),
        };
        let (cx, cy) = (24.0 * s, layout.orb.y as f32 + 18.0 * s);
        for (radius, color) in [
            (11.0, Color::rgba(orb.r(), orb.g(), orb.b(), 45)),
            (6.0, orb),
        ] {
            fill(
                &mut p,
                &PathBuilder::from_circle(cx, cy, radius * s).unwrap(),
                color,
            );
        }
        self.status(&mut p, layout, state, phase, orb);
        self.editor(&mut p, layout, command, *state == PillState::Editing);
        self.buttons(&mut p, layout);
        Ok(p)
    }

    fn status(
        &mut self,
        p: &mut Pixmap,
        layout: &PillLayout,
        state: &PillState,
        phase: Option<HudPhase>,
        orb: Color,
    ) {
        let s = layout.scale;
        let px = |n: f32| (s * n).round() as u32;
        let status = layout.status;
        if let PillState::Reviewing(prompt) = state {
            let row = Rect {
                y: px(14.) as i32,
                height: px(22.),
                ..status
            };
            let compact = layout.bounds.width <= 280 || row.width < px(280.);
            let timer = state.review_timer(Instant::now(), compact).unwrap();
            let title_width = px(134.).min(row.width.saturating_sub(px(42.)));
            self.text(
                p,
                Rect {
                    width: title_width,
                    ..row
                },
                state.status(),
                INK,
                (14.0 * s, Weight::BOLD, Align::Left),
                false,
            );
            self.text(
                p,
                Rect {
                    x: row.x + title_width as i32,
                    width: row.width.saturating_sub(title_width),
                    ..row
                },
                &timer,
                orb,
                (13.0 * s, Weight::MEDIUM, Align::Left),
                false,
            );
            self.text(
                p,
                Rect {
                    y: px(39.) as i32,
                    ..row
                },
                &prompt.summary,
                MUTED,
                (14.0 * s, Weight::NORMAL, Align::Left),
                false,
            );
        } else {
            self.text(
                p,
                status,
                phase.map_or_else(|| state.status(), HudPhase::label),
                INK,
                (14.0 * s, Weight::SEMIBOLD, Align::Left),
                false,
            );
        }
    }

    fn editor(&mut self, p: &mut Pixmap, layout: &PillLayout, command: &str, editing: bool) {
        let s = layout.scale;
        let px = |n: f32| (s * n).round() as u32;
        if let Some(input) = layout.editor
            && let Some(bg) = rounded(input, 12.0 * s)
        {
            fill(p, &bg, Color::rgb(30, 32, 37));
            if editing {
                stroke(p, &bg, ACCENT, 1.5 * s);
            }
            let (text, color) = if command.is_empty() && !editing && input.width < px(228.) {
                (STATUS_EDITING, MUTED)
            } else if command.is_empty() && !editing {
                (PLACEHOLDER_INPUT, MUTED)
            } else {
                (command, INK)
            };
            let area = inset(input, px(11.), 0);
            let width = self.text(
                p,
                area,
                text,
                color,
                (13.0 * s, Weight::NORMAL, Align::Left),
                editing,
            );
            if editing && area.width > 0 {
                let x = area.x + width.min(area.width as i32);
                if let Some(cursor) =
                    tiny_skia::Rect::from_xywh(x as f32, area.y as f32 + 8.0 * s, 1.5 * s, 20.0 * s)
                {
                    p.fill_rect(cursor, &paint(ACCENT), Transform::identity(), None);
                }
            }
        }
    }

    fn buttons(&mut self, p: &mut Pixmap, layout: &PillLayout) {
        let s = layout.scale;
        for (rect, label, background, foreground) in [
            (layout.stop, BTN_STOP, Color::rgb(200, 30, 30), WHITE),
            (layout.resume, BTN_RESUME, ACCENT, WHITE),
            (layout.confirm, BTN_CONFIRM, INK, Color::rgb(20, 21, 24)),
            (layout.cancel, BTN_CANCEL, Color::rgb(39, 42, 48), INK),
        ] {
            let Some(rect) = rect else { continue };
            if let Some(bg) = rounded(rect, 12.0 * s) {
                fill(p, &bg, background);
                self.text(
                    p,
                    rect,
                    label,
                    foreground,
                    (14.0 * s, Weight::BOLD, Align::Center),
                    false,
                );
            }
        }
    }
}

impl HudPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Thinking => PHASE_THINKING,
            Self::Locating => PHASE_LOCATING,
            Self::Moving => PHASE_MOVING,
            Self::Clicking => PHASE_CLICKING,
            Self::Dragging => PHASE_DRAGGING,
            Self::Scrolling => PHASE_SCROLLING,
            Self::Typing => PHASE_TYPING,
            Self::Checking => PHASE_CHECKING,
        }
    }
}

fn draw_breathe(p: &mut Pixmap, layout: &PillLayout, listening: bool, elapsed: f32) {
    let s = layout.scale;
    let amplitude = 0.5 - 0.5 * (elapsed * std::f32::consts::TAU / 2.).cos();
    let color = if listening {
        ACCENT
    } else {
        Color::rgb(34, 197, 94)
    };
    if let Some(circle) = PathBuilder::from_circle(
        24. * s,
        layout.orb.y as f32 + 18. * s,
        (10. + 5. * amplitude) * s,
    ) {
        fill(p, &circle, alpha(color, 0.08 + 0.17 * amplitude));
    }
}

/// Reuse `scratch` across animation frames, restoring only the small orb
/// bounding box from `base` instead of cloning the full pill pixmap every tick.
pub(super) fn breathe_into<'a>(
    scratch: &'a mut Option<Pixmap>,
    base: &Pixmap,
    layout: &PillLayout,
    listening: bool,
    elapsed: f32,
) -> &'a Pixmap {
    let reuse = scratch
        .as_ref()
        .is_some_and(|buf| buf.width() == base.width() && buf.height() == base.height());
    let dst = if reuse {
        let buf = scratch.as_mut().unwrap();
        let w = base.width() as usize;
        let h = base.height() as usize;
        let x0 = (layout.orb.x.saturating_sub(2)).max(0) as usize;
        let y0 = (layout.orb.y.saturating_sub(2)).max(0) as usize;
        let x1 = (x0 + layout.orb.width as usize + 4).min(w);
        let y1 = (y0 + layout.orb.height as usize + 4).min(h);
        let src_px = base.pixels();
        let dst_px = buf.pixels_mut();
        for y in y0..y1 {
            let start = y * w + x0;
            let end = y * w + x1;
            dst_px[start..end].copy_from_slice(&src_px[start..end]);
        }
        buf
    } else {
        scratch.insert(base.clone())
    };
    draw_breathe(dst, layout, listening, elapsed);
    dst
}

#[cfg(test)]
fn breathe(base: &Pixmap, layout: &PillLayout, listening: bool, elapsed: f32) -> Pixmap {
    let mut p = base.clone();
    draw_breathe(&mut p, layout, listening, elapsed);
    p
}

fn alpha(c: Color, opacity: f32) -> Color {
    Color::rgba(c.r(), c.g(), c.b(), (c.a() as f32 * opacity) as u8)
}

struct Marks<'a> {
    pixels: &'a mut Pixmap,
    damage: Vec<Rect>,
    scale: f32,
}

impl Marks<'_> {
    fn mark(&mut self, path: &Path, padding: f32) {
        let b = path.bounds();
        let pad = padding * self.scale + 1.;
        let x = (b.left() - pad).floor().max(0.) as i32;
        let y = (b.top() - pad).floor().max(0.) as i32;
        let right = ((b.right() + pad).ceil() as u32).min(self.pixels.width());
        let bottom = ((b.bottom() + pad).ceil() as u32).min(self.pixels.height());
        if right > x as u32 && bottom > y as u32 {
            self.damage.push(Rect {
                x,
                y,
                width: right - x as u32,
                height: bottom - y as u32,
            });
        }
    }

    fn ring(&mut self, (x, y): (f32, f32), radius: f32, opacity: f32, glow: bool) {
        let s = self.scale;
        if let Some(path) = PathBuilder::from_circle(x, y, radius * s) {
            self.mark(&path, 5.);
            if glow {
                stroke(
                    self.pixels,
                    &path,
                    alpha(GLASS_GLOW, opacity * 0.16),
                    7. * s,
                );
                stroke(
                    self.pixels,
                    &path,
                    alpha(SOFT_SHADOW, opacity * 0.18),
                    2.6 * s,
                );
                stroke(
                    self.pixels,
                    &path,
                    alpha(GLASS_LINE, opacity * 0.72),
                    1.35 * s,
                );
            } else {
                stroke(
                    self.pixels,
                    &path,
                    alpha(GLASS_GLOW, opacity * 0.26),
                    4.5 * s,
                );
                stroke(
                    self.pixels,
                    &path,
                    alpha(SOFT_SHADOW, opacity * 0.20),
                    2.4 * s,
                );
                stroke(
                    self.pixels,
                    &path,
                    alpha(GLASS_LINE, opacity * 0.90),
                    1.5 * s,
                );
            }
        }
    }

    fn target(&mut self, b: Option<Rect>, (x, y): (f32, f32), opacity: f32) {
        let s = self.scale;
        if let Some(rect) = b {
            if let Some(path) = rounded(rect, 8. * s) {
                self.mark(&path, 3.);
                fill(self.pixels, &path, alpha(GLASS_GLOW, opacity * 0.08));
                stroke(
                    self.pixels,
                    &path,
                    alpha(SOFT_SHADOW, opacity * 0.18),
                    2.6 * s,
                );
                stroke(
                    self.pixels,
                    &path,
                    alpha(GLASS_LINE, opacity * 0.85),
                    1.4 * s,
                );
            }
        } else if let Some(path) = PathBuilder::from_circle(x, y, 21.0 * s) {
            self.mark(&path, 4.);
            stroke(
                self.pixels,
                &path,
                alpha(GLASS_GLOW, opacity * 0.22),
                4. * s,
            );
            stroke(
                self.pixels,
                &path,
                alpha(SOFT_SHADOW, opacity * 0.18),
                2.4 * s,
            );
            stroke(
                self.pixels,
                &path,
                alpha(GLASS_LINE, opacity * 0.78),
                1.35 * s,
            );
        }
    }
}

impl Renderer {
    pub(super) fn cues(
        &mut self,
        pixels: &mut Pixmap,
        cues: &native::Cues,
        workspace: Rect,
        layout: &PillLayout,
    ) -> Vec<Rect> {
        let s = layout.scale;
        let point = |(x, y): (i32, i32)| {
            (
                x.saturating_sub(workspace.x) as f32 + 0.5,
                y.saturating_sub(workspace.y) as f32 + 0.5,
            )
        };
        let mut marks = Marks {
            pixels,
            damage: vec![],
            scale: s,
        };
        if let Some((target, opacity)) = cues.target {
            let b = target.bounds.map(|r| Rect {
                x: r.x.saturating_sub(workspace.x),
                y: r.y.saturating_sub(workspace.y),
                ..r
            });
            marks.target(b, point(target.point), opacity);
        }
        if let Some((from, to)) = cues.drag {
            let (x, y) = point(from);
            let (u, v) = point(to);
            let mut path = PathBuilder::new();
            path.move_to(x, y);
            path.line_to(u, v);
            if let Some(path) = path.finish() {
                marks.mark(&path, 2.);
                stroke(marks.pixels, &path, alpha(SOFT_SHADOW, 0.22), 2.4 * s);
                stroke(marks.pixels, &path, alpha(GLASS_GLOW, 0.85), 1.5 * s);
            }
            marks.ring((u, v), 8., 1., false);
        }
        if let Some((p, t)) = cues.ripple {
            marks.ring(point(p), 32. - 24. * (1. - t).powi(3), 1. - t, false);
        }
        if let Some(text) = &cues.shortcut {
            let mut badge = layout.badge(text);
            badge.x -= workspace.x;
            badge.y -= workspace.y;
            if let Some(path) = rounded(badge, 10. * s) {
                marks.mark(&path, 2.);
                fill(marks.pixels, &path, DARK);
                stroke(marks.pixels, &path, RIM, 1.5 * s);
                self.text(
                    marks.pixels,
                    badge,
                    text,
                    INK,
                    (14. * s, Weight::BOLD, Align::Center),
                    false,
                );
            }
        }
        marks.damage
    }
}

/// Keep the small patch under the cursor, including any stationary target,
/// vector or badge. Moving the pointer alone does not repaint those layers.
pub(super) fn halo(
    pixels: &mut Pixmap,
    (x, y): (i32, i32),
    workspace: Rect,
    scale: f32,
) -> Option<(Rect, Pixmap)> {
    use tiny_skia::IntRect;
    let x = x.checked_sub(workspace.x)?;
    let y = y.checked_sub(workspace.y)?;
    let radius = (19. * scale).ceil() as i32 + 1;
    let area = IntRect::from_ltrb(
        x.checked_sub(radius)?,
        y.checked_sub(radius)?,
        x.checked_add(radius + 1)?,
        y.checked_add(radius + 1)?,
    )?
    .intersect(&IntRect::from_xywh(0, 0, pixels.width(), pixels.height())?)?;
    let patch = pixels.clone_rect(area)?;
    let mut marks = Marks {
        pixels,
        damage: vec![],
        scale,
    };
    marks.ring((x as f32 + 0.5, y as f32 + 0.5), 12., 1., true);
    Some((
        Rect {
            x: area.x(),
            y: area.y(),
            width: area.width(),
            height: area.height(),
        },
        patch,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn div255_matches_rounded_division_exhaustively() {
        for v in 0..=255 * 255 {
            assert_eq!(div255(v), ((v + 127) / 255) as u8, "mismatch at {v}");
        }
    }

    #[test]
    fn breathe_into_matches_full_clone_across_frames() {
        let workspace = Rect {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        };
        let scene = Scene {
            revision: 1,
            bounds: workspace,
            shapes: vec![],
            pill: PillState::Running,
        };
        let layout = PillLayout::with_options(
            &scene,
            workspace,
            HudOptions {
                top_offset: DEFAULT_TOP_OFFSET,
                scale: Some(2.0),
            },
        );
        let mut renderer = Renderer::new();
        let base = renderer
            .pill(&scene.pill, &layout, "Click the submit button", None)
            .unwrap();
        let mut scratch = None;
        for elapsed in [0.0f32, 0.25, 0.75, 1.0, 1.5, 2.0] {
            let expected = breathe(&base, &layout, false, elapsed);
            let actual = breathe_into(&mut scratch, &base, &layout, false, elapsed);
            assert_eq!(actual.data(), expected.data(), "elapsed={elapsed}");
        }
    }
}
