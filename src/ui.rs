//! Storm controls and solver telemetry.

use bevy::{
    picking::hover::Hovered,
    prelude::*,
    ui::Pressed,
    ui_widgets::{Activate, Button, observe},
};

use crate::{Orbit, SceneState, link::Link};

const INK: Color = Color::srgb(0.89, 0.94, 0.90);
const MUTED: Color = Color::srgb(0.64, 0.74, 0.70);
const ACCENT: Color = Color::srgb(0.66, 0.85, 0.71);
const PANEL: Color = Color::srgba(0.055, 0.095, 0.093, 0.93);
const LINE: Color = Color::srgb(0.21, 0.32, 0.30);
const BUTTON: Color = Color::srgb(0.13, 0.22, 0.21);
const HOVER: Color = Color::srgb(0.23, 0.36, 0.33);

#[derive(Component, Clone, Copy)]
pub enum Action {
    Toggle,
    Reset,
    Calm,
    Strong,
    Camera,
    SwitchBackend,
}

#[derive(Component, Clone, Copy)]
pub enum Readout {
    Phase,
    Toggle,
    Strength,
    Clock,
    Engine,
    BackendSwitch,
}

fn text(font: &Handle<Font>, value: &str, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(value),
        TextFont {
            font: font.clone().into(),
            font_size: FontSize::Px(size),
            ..default()
        },
        TextColor(color),
    )
}

fn card(node: Node) -> impl Bundle {
    (node, BackgroundColor(PANEL), BorderColor::all(LINE))
}

fn button(
    font: &Handle<Font>,
    action: Action,
    label: &str,
    primary: bool,
    readout: Option<Readout>,
) -> impl Bundle {
    let content = (
        text(font, label, 15.0, if primary { PANEL } else { INK }),
        Pickable::IGNORE,
    );
    // Capture the initial label in the child so it can change independently of the button.
    let child = move |parent: &mut ChildSpawner| {
        let mut entity = parent.spawn(content);
        if let Some(readout) = readout {
            entity.insert(readout);
        }
    };
    (
        Button,
        Hovered::default(),
        action,
        observe(click),
        Node {
            border_radius: BorderRadius::all(px(7)),
            min_width: px(34),
            min_height: px(35),
            padding: UiRect::horizontal(px(11)),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BackgroundColor(if primary { ACCENT } else { BUTTON }),
        Children::spawn(SpawnWith(child)),
    )
}

pub fn setup(mut commands: Commands, assets: Res<AssetServer>) {
    let font: Handle<Font> = assets.load("fonts/NotoSans-Regular.ttf");
    let bold: Handle<Font> = assets.load("fonts/NotoSans-Bold.ttf");
    commands
        .spawn(card(Node {
            position_type: PositionType::Absolute,
            left: px(24),
            top: px(24),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
            padding: UiRect::all(px(18)),
            border: UiRect::all(px(1)),
            border_radius: BorderRadius::all(px(12)),
            min_width: px(254),
            ..default()
        }))
        .with_children(|parent| {
            parent.spawn(text(&bold, "Dead tree storm", 27.0, INK));
            parent.spawn((
                text(&font, "Loading physics…", 14.0, ACCENT),
                Readout::Phase,
                Node {
                    max_width: px(360),
                    ..default()
                },
            ));
            parent
                .spawn(Node {
                    column_gap: px(7),
                    margin: UiRect::top(px(7)),
                    ..default()
                })
                .with_children(|parent| {
                    parent.spawn(button(
                        &font,
                        Action::Toggle,
                        "Start storm",
                        true,
                        Some(Readout::Toggle),
                    ));
                    parent.spawn(button(&font, Action::Reset, "Reset", false, None));
                });
            parent
                .spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: px(6),
                    margin: UiRect::top(px(2)),
                    ..default()
                })
                .with_children(|parent| {
                    parent.spawn((text(&font, "Wind 100%", 14.0, MUTED), Readout::Strength));
                    parent.spawn(Node {
                        flex_grow: 1.0,
                        ..default()
                    });
                    parent.spawn(button(&font, Action::Calm, "-", false, None));
                    parent.spawn(button(&font, Action::Strong, "+", false, None));
                });
        });
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            left: px(24),
            right: px(24),
            bottom: px(24),
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::End,
            flex_wrap: FlexWrap::Wrap,
            row_gap: px(8),
            ..default()
        })
        .with_children(|parent| {
            parent
                .spawn(card(Node {
                    column_gap: px(12),
                    padding: UiRect::all(px(9)),
                    align_items: AlignItems::Center,
                    flex_wrap: FlexWrap::Wrap,
                    row_gap: px(6),
                    border: UiRect::all(px(1)),
                    border_radius: BorderRadius::all(px(10)),
                    ..default()
                }))
                .with_children(|parent| {
                    parent.spawn(button(&font, Action::Camera, "Switch view  C", false, None));
                    parent.spawn(text(
                        &font,
                        "Right drag  Orbit    /    Scroll  Zoom",
                        13.0,
                        MUTED,
                    ));
                });
            parent
                .spawn(card(Node {
                    column_gap: px(12),
                    padding: UiRect::all(px(9)),
                    align_items: AlignItems::Center,
                    border: UiRect::all(px(1)),
                    border_radius: BorderRadius::all(px(10)),
                    ..default()
                }))
                .with_children(|parent| {
                    parent.spawn((text(&font, "0.0 s", 14.0, INK), Readout::Clock));
                    parent.spawn((text(&font, "Cloth solver", 14.0, MUTED), Readout::Engine));
                    parent.spawn(button(
                        &font,
                        Action::SwitchBackend,
                        "Switch solver  B",
                        false,
                        Some(Readout::BackendSwitch),
                    ));
                });
        });
}

fn click(
    event: On<Activate>,
    actions: Query<&Action>,
    link: Res<Link>,
    mut scene: ResMut<SceneState>,
    mut orbit: ResMut<Orbit>,
) {
    if let Ok(&action) = actions.get(event.entity) {
        apply(action, &mut scene, &mut orbit, &link);
    }
}

fn apply(action: Action, scene: &mut SceneState, orbit: &mut Orbit, link: &Link) {
    match action {
        Action::Toggle if scene.ready => scene.running = !scene.running,
        Action::Reset => {
            scene.running = scene.ready;
            scene.reset = true;
            scene.switch_error = None;
        }
        Action::Calm => scene.intensity = (scene.intensity - 0.1).max(0.5),
        Action::Strong => scene.intensity = (scene.intensity + 0.1).min(1.5),
        Action::Camera => orbit.toggle_view(),
        Action::SwitchBackend if scene.ready && scene.switching.is_none() => {
            let mut shared = link.0.lock().unwrap();
            if shared.error.is_none() {
                let next = scene.backend.other();
                shared.input.backend = Some(next);
                scene.switching = Some(next);
                scene.switch_error = None;
            }
        }
        Action::Toggle | Action::SwitchBackend => {}
    }
}

pub fn input(
    keys: Res<ButtonInput<KeyCode>>,
    link: Res<Link>,
    mut buttons: Query<(&Hovered, Has<Pressed>, &Action, &mut BackgroundColor)>,
    mut scene: ResMut<SceneState>,
    mut orbit: ResMut<Orbit>,
) {
    for (key, action) in [
        (KeyCode::Space, Action::Toggle),
        (KeyCode::KeyR, Action::Reset),
        (KeyCode::KeyQ, Action::Calm),
        (KeyCode::KeyE, Action::Strong),
        (KeyCode::KeyC, Action::Camera),
        (KeyCode::KeyB, Action::SwitchBackend),
    ] {
        if keys.just_pressed(key) {
            apply(action, &mut scene, &mut orbit, &link);
        }
    }

    for (hovered, pressed, action, mut background) in &mut buttons {
        let primary = matches!(action, Action::Toggle);
        let highlight = hovered.0 || pressed;
        let color = match (highlight, primary) {
            (false, true) => ACCENT,
            (false, false) => BUTTON,
            (true, true) => Color::srgb(0.78, 0.94, 0.77),
            (true, false) => HOVER,
        };
        if background.0 != color {
            background.0 = color;
        }
    }
}

pub fn refresh(scene: Res<SceneState>, link: Res<Link>, mut labels: Query<(&Readout, &mut Text)>) {
    let error = link.0.lock().unwrap().error.clone();
    for (kind, mut text) in &mut labels {
        let value = match kind {
            Readout::Phase => match &error {
                Some(error) => error.clone(),
                None if !scene.ready => "Loading physics…".into(),
                None if let Some(target) = scene.switching => {
                    format!("Switching to {}…", target.label())
                }
                None if let Some(error) = &scene.switch_error => {
                    format!("Solver switch failed · {error}")
                }
                None if !scene.running => "Paused".into(),
                None if scene.elapsed < 2.0 => "Storm forming".into(),
                None => "Storm active".into(),
            },
            Readout::Toggle if scene.running => "Pause storm".into(),
            Readout::Toggle if scene.elapsed > 0.0 => "Resume storm".into(),
            Readout::Toggle => "Start storm".into(),
            Readout::Strength => format!("Wind {:.0}%", scene.intensity * 100.0),
            Readout::Clock => format!("{:.1} s", scene.elapsed),
            Readout::Engine if scene.ms >= 0.05 => {
                format!("{} · {:.1} ms", scene.backend.label(), scene.ms)
            }
            Readout::Engine if scene.ready => format!(
                "{} · {}",
                scene.backend.label(),
                if scene.cuda { "CUDA" } else { "CPU" }
            ),
            Readout::Engine => "Cloth solver".into(),
            Readout::BackendSwitch if scene.switching.is_some() => "Switching…".into(),
            Readout::BackendSwitch if scene.ready => {
                format!("Use {}  B", scene.backend.other().label())
            }
            Readout::BackendSwitch => "Switch solver  B".into(),
        };
        if text.0 != value {
            text.0 = value;
        }
    }
}
