//! Live wind tuning and optional simulation overlays.

use bevy::{gizmos::config::DefaultGizmoConfigGroup, prelude::*};
use bevy_egui::{EguiContexts, egui};

use crate::{
    SceneState,
    link::{DebugTopology, WindSettings},
};

const WIND: egui::Color32 = egui::Color32::from_rgb(103, 239, 221);
const ARENA: egui::Color32 = egui::Color32::from_rgb(255, 189, 106);
const COLLIDER: egui::Color32 = egui::Color32::from_rgb(133, 170, 255);
const TEXT: egui::Color32 = egui::Color32::from_rgb(227, 240, 230);
const MUTED: egui::Color32 = egui::Color32::from_rgb(164, 186, 179);

#[derive(Default, Resource)]
pub struct DebugPanel {
    pub open: bool,
    pub wind_vectors: bool,
    arena_bounds: bool,
    tree_collider: bool,
}

#[derive(Default, Resource)]
pub struct DebugScene {
    pub topology: Option<DebugTopology>,
    pub wind_velocities: Vec<Vec3>,
}

pub fn setup_gizmos(mut configs: ResMut<GizmoConfigStore>) {
    let (config, _) = configs.config_mut::<DefaultGizmoConfigGroup>();
    config.depth_bias = -0.0003;
    config.line.width = 1.5;
}

/// Applies the shared dark panel theme once per caller.
pub fn style(ctx: &egui::Context, styled: &mut bool) {
    if *styled {
        return;
    }
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.visuals.widgets.noninteractive.fg_stroke.color = TEXT;
        style.visuals.widgets.inactive.fg_stroke.color = TEXT;
        style.visuals.weak_text_color = Some(MUTED);
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(13.0));
        style
            .text_styles
            .insert(egui::TextStyle::Button, egui::FontId::proportional(13.0));
    });
    *styled = true;
}

pub fn draw_panel(
    mut contexts: EguiContexts,
    mut panel: ResMut<DebugPanel>,
    mut scene: ResMut<SceneState>,
    mut styled: Local<bool>,
) {
    if !panel.open {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    style(ctx, &mut styled);
    let panel = &mut *panel;
    let applied_wind = (scene.strength * 100.0).round();
    let wind_on = scene.wind_on;
    let wind = &mut scene.wind;
    let screen = ctx.content_rect();
    let y = if screen.height() >= 720.0 {
        226.0
    } else {
        16.0
    };
    egui::Window::new(egui::RichText::new("Storm tuning").strong().color(TEXT))
        .open(&mut panel.open)
        .default_pos(screen.min + egui::vec2(24.0, y))
        .default_size([330.0, 365.0])
        .collapsible(false)
        .resizable(false)
        .vscroll(true)
        .frame(
            egui::Frame::window(&ctx.global_style())
                .fill(egui::Color32::from_rgb(18, 30, 30))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(54, 82, 77)))
                .corner_radius(8)
                .inner_margin(14),
        )
        .show(ctx, |ui| {
            ui.spacing_mut().slider_width = 136.0;
            ui.heading("Airflow");
            egui::Grid::new("airflow_controls")
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for (label, value, help) in [
                        (
                            "Wind strength",
                            &mut wind.strength,
                            "Scales the entire wind field.",
                        ),
                        (
                            "Circulation",
                            &mut wind.circulation,
                            "Flow around the trunk.",
                        ),
                        ("Inflow", &mut wind.inflow, "Flow toward the trunk."),
                        ("Updraft", &mut wind.updraft, "Vertical lift in the vortex."),
                        ("Gusts", &mut wind.gusts, "Variation in the updraft."),
                    ] {
                        ui.label(label).on_hover_text(help);
                        ui.add(egui::Slider::new(value, 0..=WindSettings::MAX_PERCENT).suffix("%"));
                        ui.end_row();
                    }
                });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .button("No wind")
                    .on_hover_text("Set wind strength to 0%.")
                    .clicked()
                {
                    wind.strength = 0;
                }
                if ui.button("Restore defaults").clicked() {
                    *wind = WindSettings::default();
                }
                ui.weak(format!("Applied {applied_wind:.0}%"));
            });
            if !wind_on {
                ui.weak("Wind is switched off (Space).");
            } else if wind.is_calm() {
                ui.weak("Cloth still responds to gravity and contact.");
            }
            ui.add_space(6.0);
            ui.separator();
            ui.heading("Debug layers");
            for (visible, label, color, help) in [
                (
                    &mut panel.wind_vectors,
                    "Wind vectors",
                    WIND,
                    "Sampled airflow direction and speed.",
                ),
                (
                    &mut panel.arena_bounds,
                    "Arena bounds",
                    ARENA,
                    "The floor, invisible walls, and ceiling.",
                ),
                (
                    &mut panel.tree_collider,
                    "Tree collider",
                    COLLIDER,
                    "The collision mesh shared by both solvers.",
                ),
            ] {
                ui.checkbox(visible, egui::RichText::new(label).color(color))
                    .on_hover_text(help);
            }
        });
}

pub fn draw_layers(panel: Res<DebugPanel>, debug: Res<DebugScene>, mut gizmos: Gizmos) {
    let Some(topology) = &debug.topology else {
        return;
    };
    if panel.arena_bounds {
        let width = topology.arena_half_width * 2.0;
        let height = topology.arena_ceiling;
        gizmos.cube(
            Transform::from_xyz(0.0, height * 0.5, 0.0).with_scale(Vec3::new(width, height, width)),
            color(ARENA),
        );
    }
    if panel.tree_collider {
        for &[a, b] in &topology.tree_edges {
            gizmos.line(
                topology.tree_vertices[a].into(),
                topology.tree_vertices[b].into(),
                color(COLLIDER),
            );
        }
    }
    if panel.wind_vectors {
        for (&point, &velocity) in topology.wind_samples.iter().zip(&debug.wind_velocities) {
            let point = Vec3::from_array(point);
            let arrow = velocity * 0.055;
            if arrow.length_squared() > 0.0004 {
                gizmos.arrow(point, point + arrow, color(WIND));
            }
        }
    }
}

fn color(swatch: egui::Color32) -> Color {
    let [r, g, b, _] = swatch.to_array();
    Color::srgb_u8(r, g, b)
}
