//! F2 performance overlay: render, process, simulation, and link timings.

use std::collections::VecDeque;

use bevy::{
    diagnostic::{
        DiagnosticPath, DiagnosticsStore, FrameTimeDiagnosticsPlugin, SystemInfo,
        SystemInformationDiagnosticsPlugin,
    },
    prelude::*,
    render::renderer::RenderAdapterInfo,
};
use bevy_egui::{EguiContexts, egui};

use crate::{
    SceneState, debug_panel,
    link::{Link, SIM_HZ},
};

/// Samples kept for the graphs (four seconds at 60 fps).
pub const HISTORY: usize = 240;
const BUDGET_MS: f32 = 1000.0 / SIM_HZ as f32;

const RENDER: egui::Color32 = egui::Color32::from_rgb(133, 170, 255);
const SIM: egui::Color32 = egui::Color32::from_rgb(103, 239, 221);
const WARN: egui::Color32 = egui::Color32::from_rgb(255, 189, 106);
const TEXT: egui::Color32 = egui::Color32::from_rgb(227, 240, 230);
const MUTED: egui::Color32 = egui::Color32::from_rgb(164, 186, 179);

#[derive(Resource)]
pub struct PerfPanel {
    pub open: bool,
    frame_ms: VecDeque<f32>,
    step_ms: VecDeque<f32>,
    last_ticks: u64,
    rate_clock: f32,
    tick_rate: f32,
    round_trip_ms: f32,
    pub objects: usize,
    pub vertices: usize,
    pub triangles: usize,
}

impl Default for PerfPanel {
    fn default() -> Self {
        Self {
            open: false,
            frame_ms: VecDeque::with_capacity(HISTORY),
            step_ms: VecDeque::with_capacity(HISTORY),
            last_ticks: 0,
            rate_clock: 0.0,
            tick_rate: 0.0,
            round_trip_ms: 0.0,
            objects: 0,
            vertices: 0,
            triangles: 0,
        }
    }
}

fn push(history: &mut VecDeque<f32>, value: f32) {
    if history.len() == HISTORY {
        history.pop_front();
    }
    history.push_back(value);
}

/// Records timings every frame so the graphs are already filled when opened.
pub fn sample(
    time: Res<Time>,
    link: Res<Link>,
    scene: Res<SceneState>,
    mut perf: ResMut<PerfPanel>,
) {
    let dt = time.delta_secs();
    push(&mut perf.frame_ms, dt * 1000.0);
    push(&mut perf.step_ms, scene.ms);
    let (ticks, round_trip_ms) = {
        let shared = link.0.lock().unwrap();
        (shared.ticks, shared.round_trip_ms)
    };
    perf.round_trip_ms = round_trip_ms;
    perf.rate_clock += dt;
    if perf.rate_clock >= 0.5 {
        perf.tick_rate = ticks.saturating_sub(perf.last_ticks) as f32 / perf.rate_clock;
        perf.last_ticks = ticks;
        perf.rate_clock = 0.0;
    }
}

pub fn draw_panel(
    mut contexts: EguiContexts,
    mut perf: ResMut<PerfPanel>,
    scene: Res<SceneState>,
    diagnostics: Res<DiagnosticsStore>,
    (system, adapter): (Option<Res<SystemInfo>>, Option<Res<RenderAdapterInfo>>),
    mut styled: Local<bool>,
) {
    if !perf.open {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    debug_panel::style(ctx, &mut styled);
    let read = |path: &DiagnosticPath| {
        diagnostics
            .get(path)
            .and_then(|d| d.smoothed())
            .map(|v| v as f32)
    };
    let fps = read(&FrameTimeDiagnosticsPlugin::FPS);
    let process_cpu = read(&SystemInformationDiagnosticsPlugin::PROCESS_CPU_USAGE);
    let process_mem = read(&SystemInformationDiagnosticsPlugin::PROCESS_MEM_USAGE);
    let system_cpu = read(&SystemInformationDiagnosticsPlugin::SYSTEM_CPU_USAGE);
    let system_mem = read(&SystemInformationDiagnosticsPlugin::SYSTEM_MEM_USAGE);

    let perf = &mut *perf;
    let screen = ctx.content_rect();
    let mut open = perf.open;
    egui::Window::new(egui::RichText::new("Performance").strong().color(TEXT))
        .open(&mut open)
        .default_pos(egui::pos2(screen.max.x - 344.0, screen.min.y + 16.0))
        .default_width(320.0)
        .collapsible(false)
        .resizable(false)
        .frame(
            egui::Frame::window(&ctx.global_style())
                .fill(egui::Color32::from_rgb(18, 30, 30))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(54, 82, 77)))
                .corner_radius(8)
                .inner_margin(14),
        )
        .show(ctx, |ui| {
            ui.set_width(300.0);
            let (frame_avg, frame_max) = stats(&perf.frame_ms);
            ui.heading("Render");
            rows(ui, "render_rows", |ui| {
                row(ui, "FPS", fps.map_or("–".into(), |v| format!("{v:.0}")), None);
                row(
                    ui,
                    "Frame time",
                    format!("{frame_avg:.2} ms avg · {frame_max:.1} ms max"),
                    (frame_max > 2.0 * BUDGET_MS).then_some(WARN),
                );
            });
            sparkline(ui, &perf.frame_ms, BUDGET_MS, RENDER);

            ui.add_space(6.0);
            ui.heading("Simulation");
            let (step_avg, step_max) = stats(&perf.step_ms);
            let device = if scene.cuda { "CUDA" } else { "CPU" };
            rows(ui, "sim_rows", |ui| {
                row(
                    ui,
                    "Solver",
                    format!("{} · {device}", scene.backend.label()),
                    None,
                );
                row(
                    ui,
                    "Step",
                    format!("{step_avg:.2} ms avg · {step_max:.1} ms max"),
                    (step_avg > BUDGET_MS).then_some(WARN),
                )
                .on_hover_text(format!(
                    "Server time for one {SIM_HZ} Hz tick. Over {BUDGET_MS:.1} ms the storm runs slower than real time."
                ));
                row(
                    ui,
                    "Server ticks",
                    format!("{:.0} / {SIM_HZ} Hz", perf.tick_rate),
                    (scene.running && perf.tick_rate < 0.9 * SIM_HZ as f32).then_some(WARN),
                )
                .on_hover_text("Requests answered per second. Paused ticks still count.");
                row(
                    ui,
                    "Round trip",
                    format!("{:.2} ms", perf.round_trip_ms),
                    None,
                )
                .on_hover_text("Request to complete reply over the Unix socket, including the step.");
            });
            sparkline(ui, &perf.step_ms, BUDGET_MS, SIM);

            ui.add_space(6.0);
            ui.heading("Process");
            rows(ui, "process_rows", |ui| {
                row(
                    ui,
                    "CPU",
                    match (process_cpu, system_cpu) {
                        (Some(p), Some(s)) => format!("{p:.0}% app · {s:.0}% system"),
                        _ => "Measuring…".into(),
                    },
                    None,
                )
                .on_hover_text("Renderer process only; the Python server is a separate process.");
                row(
                    ui,
                    "Memory",
                    match (process_mem, system_mem) {
                        (Some(p), Some(s)) => format!("{:.0} MiB app · {s:.0}% system", p * 1024.0),
                        _ => "Measuring…".into(),
                    },
                    None,
                );
            });

            ui.add_space(6.0);
            ui.heading("Scene");
            rows(ui, "scene_rows", |ui| {
                row(ui, "Cloth objects", perf.objects.to_string(), None);
                row(
                    ui,
                    "Vertices",
                    format!("{} · {} triangles", perf.vertices, perf.triangles),
                    None,
                );
                if let Some(adapter) = &adapter {
                    row(ui, "GPU", adapter.name.clone(), None);
                }
                if let Some(system) = &system {
                    row(ui, "CPU model", system.cpu.trim().to_owned(), None);
                }
            });
        });
    perf.open = open;
}

/// Mean and maximum of a history, ignoring empty slots.
fn stats(values: &VecDeque<f32>) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let sum: f32 = values.iter().sum();
    let max = values.iter().copied().fold(0.0, f32::max);
    (sum / values.len() as f32, max)
}

fn rows(ui: &mut egui::Ui, id: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Grid::new(id)
        .num_columns(2)
        .spacing([14.0, 4.0])
        .show(ui, add);
}

fn row(
    ui: &mut egui::Ui,
    label: &str,
    value: String,
    highlight: Option<egui::Color32>,
) -> egui::Response {
    ui.label(egui::RichText::new(label).color(MUTED));
    let response = ui.label(egui::RichText::new(value).color(highlight.unwrap_or(TEXT)));
    ui.end_row();
    response
}

/// Line graph of a history with a dashed budget line.
fn sparkline(ui: &mut egui::Ui, values: &VecDeque<f32>, budget: f32, color: egui::Color32) {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 44.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(11, 20, 20));
    let top = values.iter().copied().fold(budget * 1.5, f32::max);
    let y = |v: f32| rect.bottom() - (v / top).clamp(0.0, 1.0) * (rect.height() - 2.0);
    painter.extend(egui::Shape::dashed_line(
        &[
            egui::pos2(rect.left(), y(budget)),
            egui::pos2(rect.right(), y(budget)),
        ],
        egui::Stroke::new(1.0, MUTED.gamma_multiply(0.5)),
        4.0,
        3.0,
    ));
    painter.text(
        rect.right_top() + egui::vec2(-4.0, 2.0),
        egui::Align2::RIGHT_TOP,
        format!("{top:.0} ms"),
        egui::FontId::proportional(10.0),
        MUTED,
    );
    if values.len() < 2 {
        return;
    }
    let step = rect.width() / (HISTORY - 1) as f32;
    let start = rect.right() - step * (values.len() - 1) as f32;
    let points = values
        .iter()
        .enumerate()
        .map(|(i, &v)| egui::pos2(start + step * i as f32, y(v)))
        .collect();
    painter.add(egui::Shape::line(points, egui::Stroke::new(1.5, color)));
}
