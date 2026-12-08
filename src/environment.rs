//! Photographic sky and surface materials.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor},
    light::{GeneratedEnvironmentMapLight, Skybox},
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
    transform::helper::TransformHelper,
    world_serialization::WorldInstanceReady,
};

pub fn sky(assets: &AssetServer) -> (Skybox, GeneratedEnvironmentMapLight) {
    let map = assets.load("environment/fouriesburg_mountain_cloudy.ktx2");
    (
        Skybox {
            image: Some(map.clone()),
            brightness: 440.0,
            ..default()
        },
        GeneratedEnvironmentMapLight {
            environment_map: map,
            intensity: 420.0,
            ..default()
        },
    )
}

fn surface(assets: &AssetServer, name: &str) -> StandardMaterial {
    let tile = |map, srgb| {
        assets
            .load_builder()
            .with_settings(move |settings: &mut ImageLoaderSettings| {
                settings.is_srgb = srgb;
                settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                    address_mode_u: ImageAddressMode::Repeat,
                    address_mode_v: ImageAddressMode::Repeat,
                    anisotropy_clamp: 8,
                    ..ImageSamplerDescriptor::linear()
                });
            })
            .load(format!("environment/{name}_{map}.ktx2"))
    };
    let arm = tile("arm", false);
    StandardMaterial {
        base_color_texture: Some(tile("color", true)),
        normal_map_texture: Some(tile("normal", false)),
        occlusion_texture: Some(arm.clone()),
        metallic_roughness_texture: Some(arm),
        metallic: 1.0,
        perceptual_roughness: 1.0,
        ..default()
    }
}

#[derive(Resource)]
pub struct BarkMaterial(Handle<StandardMaterial>);

pub fn terrain(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(BarkMaterial(materials.add(surface(&assets, "tree_bark"))));
    let mut material = surface(&assets, "forest_ground");
    material.base_color = Color::linear_rgb(0.63, 0.62, 0.55);
    commands.spawn((
        Mesh3d(meshes.add(ground(0, 18))),
        MeshMaterial3d(materials.add(material.clone())),
    ));
    material.alpha_mode = AlphaMode::Blend;
    commands.spawn((
        Mesh3d(meshes.add(ground(18, 60))),
        MeshMaterial3d(materials.add(material)),
    ));
}

pub fn bark(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    children: Query<&Children>,
    tree_meshes: Query<&Mesh3d>,
    transforms: TransformHelper,
    mut meshes: ResMut<Assets<Mesh>>,
    material: Res<BarkMaterial>,
) {
    for descendant in children.iter_descendants(event.entity) {
        let Ok(mesh_handle) = tree_meshes.get(descendant) else {
            continue;
        };
        let Ok(transform) = transforms.compute_global_transform(descendant) else {
            continue;
        };
        let Some(source) = meshes.get(&mesh_handle.0) else {
            continue;
        };
        let mut mesh = source.clone();
        mesh.duplicate_vertices();
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            continue;
        };
        let mut uv = Vec::with_capacity(positions.len());
        // Project each triangle along its dominant axis. Duplicated render vertices
        // let UVs break at seams without changing the GLB used by the solver.
        for face in positions.as_chunks::<3>().0 {
            let [a, b, c] = std::array::from_fn(|i| transform.transform_point(Vec3::from(face[i])));
            let n = (b - a).cross(c - a).abs();
            let axes = if n.y >= n.x.max(n.z) {
                (Vec3::X, Vec3::Z)
            } else if n.x >= n.z {
                (Vec3::Z, -Vec3::Y)
            } else {
                (Vec3::X, -Vec3::Y)
            };
            uv.extend([a, b, c].map(|p| [p.dot(axes.0), p.dot(axes.1)]));
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        if mesh.generate_tangents().is_ok() {
            commands
                .entity(descendant)
                .insert((Mesh3d(meshes.add(mesh)), MeshMaterial3d(material.0.clone())));
        }
    }
}

fn ground(first_ring: usize, last_ring: usize) -> Mesh {
    const SEGMENTS: usize = 128;
    let mut positions = Vec::new();
    let mut uv = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    for ring in first_ring..=last_ring {
        let radius = ring as f32;
        for i in 0..SEGMENTS {
            let angle = std::f32::consts::TAU * i as f32 / SEGMENTS as f32;
            let (sin, cos) = angle.sin_cos();
            let (x_m, z_m) = (radius * cos, radius * sin);
            let pattern = 0.11 * (x_m * 0.31 + z_m * 0.19).sin() * (z_m * 0.28).cos()
                + 0.06 * (x_m * 0.93 - z_m * 0.39).sin();
            let fade = ((radius - 18.0) / 42.0).clamp(0.0, 1.0);
            let alpha = 1.0 - fade * fade * (3.0 - 2.0 * fade);
            colors.push([0.93 + pattern, 0.91 + pattern, 0.84 + pattern, alpha]);
            positions.push([x_m, 0.0, z_m]);
            uv.push([x_m * 0.48, z_m * 0.48]);
            if ring < last_ring {
                let base = (ring - first_ring) * SEGMENTS;
                let a = (base + i) as u32;
                let b = (base + (i + 1) % SEGMENTS) as u32;
                let next = SEGMENTS as u32;
                indices.extend_from_slice(&[a, b, a + next, a + next, b, b + next]);
            }
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; colors.len()])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_indices(Indices::U32(indices));
    mesh.generate_tangents()
        .expect("ground mesh has normals and UVs");
    mesh
}
