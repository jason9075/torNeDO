mod debug_panel;
mod environment;
mod link;
mod perf_panel;
mod recording;
mod storm;
mod ui;

use bevy::{
    app::{AppExit, PluginGroupBuilder},
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    diagnostic::{FrameTimeDiagnosticsPlugin, SystemInformationDiagnosticsPlugin},
    gltf::GltfAssetLabel,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass, input::EguiWantsInput};

use debug_panel::{DebugPanel, DebugScene};
use link::{Backend, Link, WindSettings};
use perf_panel::PerfPanel;

const SKY: Color = Color::srgb(0.26, 0.34, 0.36);

fn main() -> AppExit {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !args.is_empty() {
        return match recording::run(&args) {
            Ok(()) => AppExit::Success,
            Err(error) => {
                eprintln!("{error}");
                AppExit::error()
            }
        };
    }

    let mut app = scene_app(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "torNeDO · Dead tree storm".into(),
            resolution: (1440, 900).into(),
            ..default()
        }),
        ..default()
    }));
    app.add_plugins((
        EguiPlugin::default(),
        FrameTimeDiagnosticsPlugin::new(perf_panel::HISTORY),
        SystemInformationDiagnosticsPlugin,
    ))
    .add_systems(
        EguiPrimaryContextPass,
        (debug_panel::draw_panel, perf_panel::draw_panel),
    )
    .add_systems(Startup, (ui::setup, debug_panel::setup_gizmos))
    .add_systems(
        Update,
        (
            link::watch_server,
            load_topology,
            ui::input,
            apply_frame,
            control_camera,
            storm::animate,
            ui::refresh,
            debug_panel::draw_layers,
            perf_panel::sample,
        )
            .chain(),
    );
    link::start(&mut app);
    app.run()
}

fn scene_app(plugins: PluginGroupBuilder) -> App {
    let mut app = App::new();
    app.add_plugins(plugins.set(AssetPlugin {
        file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
        ..default()
    }))
    .insert_resource(ClearColor(SKY))
    .init_resource::<SceneState>()
    .init_resource::<CameraView>()
    .init_resource::<DebugPanel>()
    .init_resource::<DebugScene>()
    .init_resource::<PerfPanel>()
    .add_systems(Startup, (setup, environment::terrain, storm::setup));
    app
}

#[derive(Resource)]
struct SceneState {
    running: bool,
    ready: bool,
    reset: bool,
    wind: WindSettings,
    wind_on: bool,
    elapsed: f32,
    center: Vec3,
    strength: f32,
    ms: f32,
    backend: Backend,
    cuda: bool,
    switching: Option<Backend>,
    switch_error: Option<String>,
}

impl Default for SceneState {
    fn default() -> Self {
        Self {
            running: false,
            ready: false,
            reset: false,
            wind: WindSettings::default(),
            wind_on: true,
            elapsed: 0.0,
            center: Vec3::ZERO,
            strength: 0.0,
            ms: 0.0,
            backend: Backend::default(),
            cuda: false,
            switching: None,
            switch_error: None,
        }
    }
}

impl SceneState {
    /// The wind sent to the server: the tuned field, or calm air while the wind is switched off.
    fn applied_wind(&self) -> WindSettings {
        let mut wind = self.wind;
        if !self.wind_on {
            wind.strength = 0;
        }
        wind
    }
}

#[derive(Component)]
struct ClothMesh {
    start: usize,
    count: usize,
}

#[derive(Component)]
struct ViewCamera;

#[derive(Resource)]
struct CameraView {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    zoom_distance: f32,
}

impl Default for CameraView {
    fn default() -> Self {
        Self::from_preset(Vec3::new(0.28, 2.25, 0.0), 12.5, 0.24, -0.095)
    }
}

impl CameraView {
    fn from_preset(target: Vec3, zoom_distance: f32, yaw: f32, pitch: f32) -> Self {
        let mut view = Self {
            position: target,
            yaw,
            pitch,
            zoom_distance,
        };
        view.position += view.rotation() * Vec3::Z * zoom_distance;
        view
    }

    fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }
}

fn control_camera(
    (buttons, keys): (Res<ButtonInput<MouseButton>>, Res<ButtonInput<KeyCode>>),
    time: Res<Time>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    egui_input: Res<EguiWantsInput>,
    mut view: ResMut<CameraView>,
    mut camera: Single<&mut Transform, With<ViewCamera>>,
) {
    let pointer_available = !egui_input.wants_any_pointer_input();
    if pointer_available && buttons.pressed(MouseButton::Right) {
        let pitch_limit = 89.0_f32.to_radians();
        view.yaw -= motion.delta.x * 0.006;
        view.pitch = (view.pitch - motion.delta.y * 0.005).clamp(-pitch_limit, pitch_limit);
    }
    let rotation = view.rotation();
    if pointer_available && scroll.delta.y != 0.0 {
        let distance = (view.zoom_distance * (-scroll.delta.y * 0.09).exp()).clamp(4.0, 42.0);
        let travel = view.zoom_distance - distance;
        view.position += rotation * Vec3::NEG_Z * travel;
        view.zoom_distance = distance;
    }
    if !egui_input.wants_any_keyboard_input() {
        let axis = |positive, negative| {
            f32::from(keys.pressed(positive)) - f32::from(keys.pressed(negative))
        };
        // Fly along the view: W/S follow where the camera looks, pitch included.
        let direction = rotation * Vec3::X * axis(KeyCode::KeyD, KeyCode::KeyA)
            + rotation * Vec3::NEG_Z * axis(KeyCode::KeyW, KeyCode::KeyS)
            + Vec3::Y * axis(KeyCode::KeyE, KeyCode::KeyQ);
        view.position += direction.clamp_length_max(1.0) * (5.0 * time.delta_secs());
    }
    **camera = Transform::from_translation(view.position).with_rotation(rotation);
}

fn setup(mut commands: Commands, view: Res<CameraView>, assets: Res<AssetServer>) {
    commands.spawn((
        Camera3d::default(),
        Msaa::Sample4,
        environment::sky(&assets),
        ViewCamera,
        Transform::from_translation(view.position).with_rotation(view.rotation()),
        Projection::Perspective(PerspectiveProjection {
            fov: 42.0_f32.to_radians(),
            ..default()
        }),
        AmbientLight {
            color: Color::srgb(0.71, 0.83, 0.85),
            brightness: 280.0,
            ..default()
        },
        DistanceFog {
            color: Color::srgb(0.37, 0.36, 0.34),
            falloff: FogFalloff::Linear {
                start: 22.0,
                end: 86.0,
            },
            ..default()
        },
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 4700.0,
            color: Color::srgb(0.94, 0.96, 1.0),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-6.0, 10.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 880.0,
            color: Color::srgb(0.64, 0.79, 0.84),
            ..default()
        },
        Transform::from_xyz(1.0, 2.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn load_topology(
    mut commands: Commands,
    link: Res<Link>,
    assets: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut scene: ResMut<SceneState>,
    (mut debug, mut perf): (ResMut<DebugScene>, ResMut<PerfPanel>),
) {
    let Some(topology) = link.0.lock().unwrap().topology.take() else {
        return;
    };
    commands
        .spawn((
            WorldAssetRoot(
                assets.load(GltfAssetLabel::Scene(0).from_asset("models/dead_tree.glb")),
            ),
            Transform::from_scale(Vec3::splat(topology.tree_scale)),
        ))
        .observe(environment::bark);
    let material = materials.add(StandardMaterial {
        double_sided: true,
        cull_mode: None,
        perceptual_roughness: 0.64,
        ..default()
    });
    let mut start = 0;
    for object in topology.objects {
        perf.objects += 1;
        perf.vertices += object.vertices;
        perf.triangles += object.indices.len() / 3;
        let colors: Vec<_> = object
            .colors
            .iter()
            .map(|&[r, g, b]| [r.powf(2.2), g.powf(2.2), b.powf(2.2), 1.0])
            .collect();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0; 3]; object.vertices])
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            vec![[0.0, 1.0, 0.0]; object.vertices],
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(object.indices));
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material.clone()),
            ClothMesh {
                start,
                count: object.vertices,
            },
            NoFrustumCulling,
            Visibility::Hidden,
        ));
        start += object.vertices;
    }
    scene.backend = topology.backend;
    scene.cuda = topology.device == "cuda";
    debug.topology = Some(topology.debug);
    scene.ready = true;
    scene.running = true;
}

fn apply_frame(
    link: Res<Link>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut cloth: Query<(&ClothMesh, &Mesh3d, &mut Visibility)>,
    mut scene: ResMut<SceneState>,
    panel: Res<DebugPanel>,
    mut debug: ResMut<DebugScene>,
) {
    let mut shared = link.0.lock().unwrap();
    shared.input.enabled = scene.running;
    shared.input.wind = scene.applied_wind();
    shared.input.show_wind = panel.wind_vectors;
    shared.input.reset |= std::mem::take(&mut scene.reset);
    if let Some(result) = shared.switch_result.take() {
        scene.switching = None;
        scene.switch_error = result.err();
    }
    let Some(frame) = shared.latest.take() else {
        return;
    };
    drop(shared);
    scene.elapsed = frame.time;
    scene.center = frame.center;
    scene.strength = frame.strength;
    debug.wind_velocities = frame.wind_velocities;
    if frame.backend != scene.backend || frame.time == 0.0 {
        scene.ms = 0.0;
    } else if frame.ms > 0.0 {
        scene.ms = frame.ms * 0.08 + scene.ms * 0.92;
    }
    scene.backend = frame.backend;
    scene.cuda = frame.cuda;
    for (item, handle, mut visibility) in &mut cloth {
        *visibility = Visibility::Inherited;
        if let Some(mut mesh) = meshes.get_mut(&handle.0) {
            let positions = frame.positions[item.start..item.start + item.count].to_vec();
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            mesh.compute_smooth_normals();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn right_drag_changes_view_direction_in_place() {
        let mut app = App::new();
        let view = CameraView::default();
        let before = Transform::from_translation(view.position).with_rotation(view.rotation());
        let camera = app.world_mut().spawn((ViewCamera, before)).id();
        let mut buttons = ButtonInput::default();
        buttons.press(MouseButton::Right);
        app.insert_resource(view)
            .insert_resource(buttons)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Time>()
            .insert_resource(AccumulatedMouseMotion {
                delta: Vec2::new(40.0, -30.0),
            })
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<EguiWantsInput>()
            .add_systems(Update, control_camera);

        app.update();

        let after = app.world().get::<Transform>(camera).unwrap();
        assert_eq!(after.translation, before.translation);
        assert!(after.forward().x > before.forward().x);
        assert!(after.forward().y > before.forward().y);
    }
}
