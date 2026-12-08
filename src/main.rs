mod debug_panel;
mod environment;
mod link;
mod storm;
mod ui;

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    gltf::GltfAssetLabel,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass, input::EguiWantsInput};

use debug_panel::{DebugPanel, DebugScene};
use link::{Backend, Link, WindSettings};

const SKY: Color = Color::srgb(0.26, 0.34, 0.36);

fn main() {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "torNeDO · Dead tree storm".into(),
                    resolution: (1440, 900).into(),
                    ..default()
                }),
                ..default()
            })
            .set(AssetPlugin {
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
                ..default()
            }),
    )
    .add_plugins(EguiPlugin::default())
    .insert_resource(ClearColor(SKY))
    .init_resource::<SceneState>()
    .init_resource::<Orbit>()
    .init_resource::<DebugPanel>()
    .init_resource::<DebugScene>()
    .add_systems(EguiPrimaryContextPass, debug_panel::draw_panel)
    .add_systems(
        Startup,
        (
            setup,
            environment::terrain,
            storm::setup,
            ui::setup,
            debug_panel::setup_gizmos,
        ),
    )
    .add_systems(
        Update,
        (
            link::watch_server,
            load_topology,
            ui::input,
            apply_frame,
            orbit_camera,
            storm::animate,
            ui::refresh,
            debug_panel::draw_layers,
        )
            .chain(),
    );
    link::start(&mut app);
    app.run();
}

#[derive(Resource)]
struct SceneState {
    running: bool,
    ready: bool,
    reset: bool,
    wind: WindSettings,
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

#[derive(Component)]
struct ClothMesh {
    start: usize,
    count: usize,
}

#[derive(Component)]
struct ViewCamera;

#[derive(Resource)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    radius: f32,
    target: Vec3,
    detail: bool,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            yaw: 0.24,
            pitch: 0.095,
            radius: 12.5,
            target: Vec3::new(0.28, 2.25, 0.0),
            detail: false,
        }
    }
}

impl Orbit {
    fn transform(&self) -> Transform {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let eye = self.target + self.radius * Vec3::new(sy * cp, sp, cy * cp);
        Transform::from_translation(eye).looking_at(self.target, Vec3::Y)
    }

    fn toggle_view(&mut self) {
        if self.detail {
            *self = Self::default();
        } else {
            *self = Self {
                yaw: 0.18,
                pitch: 0.01,
                radius: 7.1,
                target: Vec3::new(0.48, 2.55, 0.15),
                detail: true,
            };
        }
    }
}

fn orbit_camera(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    egui_input: Res<EguiWantsInput>,
    mut orbit: ResMut<Orbit>,
    mut camera: Single<&mut Transform, With<ViewCamera>>,
) {
    if !egui_input.wants_any_pointer_input() {
        if buttons.pressed(MouseButton::Right) {
            orbit.yaw -= motion.delta.x * 0.006;
            orbit.pitch = (orbit.pitch + motion.delta.y * 0.005).clamp(-0.23, 1.3);
        }
        orbit.radius = (orbit.radius * (-scroll.delta.y * 0.09).exp()).clamp(4.0, 42.0);
    }
    **camera = orbit.transform();
}

fn setup(mut commands: Commands, orbit: Res<Orbit>, assets: Res<AssetServer>) {
    commands.spawn((
        Camera3d::default(),
        Msaa::Sample4,
        environment::sky(&assets),
        ViewCamera,
        orbit.transform(),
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
    mut debug: ResMut<DebugScene>,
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
    shared.input.wind = scene.wind;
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
