//! Billboard dust driven by the server's storm position and time.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::{SceneState, ViewCamera};

const CLOUDS: usize = 360;
const GROUND_DUST: usize = 96;

#[derive(Component)]
pub struct Funnel;

pub fn hash(mut n: u32) -> f32 {
    n = n.wrapping_add(0x9e37_79b9);
    n = (n ^ (n >> 16)).wrapping_mul(0x85eb_ca6b);
    n = (n ^ (n >> 13)).wrapping_mul(0xc2b2_ae35);
    ((n ^ (n >> 16)) >> 8) as f32 / 16_777_216.0
}

pub fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let count = CLOUDS + GROUND_DUST;
    let mut uv = Vec::with_capacity(count * 4);
    let mut indices = Vec::with_capacity(count * 6);
    for i in 0..count as u32 {
        uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let start = i * 4;
        indices.extend([start, start + 1, start + 2, start, start + 2, start + 3]);
    }
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0; 3]; count * 4])
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; count * 4])
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.0; 4]; count * 4])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(indices));
    let mut pixels = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let st = Vec2::new(x as f32 / 31.5 - 1.0, y as f32 / 31.5 - 1.0);
            let cloud = (1.0 - st.length_squared()).max(0.0).powi(3);
            let grain = 0.83 + 0.12 * (st.x * 11.0 + st.y * 7.0).sin() + 0.05 * hash(y * 64 + x);
            pixels.extend_from_slice(&[255, 255, 255, (cloud * grain * 255.0) as u8]);
        }
    }
    let texture = images.add(Image::new(
        Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    commands.spawn((
        Funnel,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(texture),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            cull_mode: None,
            fog_enabled: false,
            ..default()
        })),
        NotShadowCaster,
        NoFrustumCulling,
        Visibility::Hidden,
    ));
}

pub fn animate(
    scene: Res<SceneState>,
    view: Single<&Transform, With<ViewCamera>>,
    mut funnel: Single<(&Mesh3d, &mut Visibility), With<Funnel>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let (handle, visibility) = &mut *funnel;
    let strength = scene.strength;
    if scene.wind.is_calm() || strength < 0.015 {
        **visibility = Visibility::Hidden;
        return;
    }
    **visibility = Visibility::Inherited;
    let t = scene.elapsed;
    let right = *view.right();
    let up = *view.up();
    let mut particles = Vec::with_capacity(CLOUDS + GROUND_DUST);
    for i in 0..(CLOUDS + GROUND_DUST) as u32 {
        let ground = i >= CLOUDS as u32;
        let seed = i * 9;
        let h = (hash(seed + 1) + t * (0.076 + 0.06 * hash(seed + 2))).fract();
        let y = if ground { 0.04 + h * h * 0.7 } else { h * 8.4 };
        let radius = if ground {
            0.55 + 3.1 * hash(seed + 3)
        } else {
            (0.66 + 0.11 * y + 0.016 * y * y) * (0.2 + 0.8 * hash(seed + 3))
        };
        let a = hash(seed + 4) * TAU - (4.0 + 2.7 * hash(seed + 5)) * t / (1.2 + radius * 0.65)
            + y * 0.29;
        let position = scene.center + Vec3::new(a.cos() * radius, y, a.sin() * radius);
        let size = if ground {
            0.6 + h * 0.7
        } else {
            0.32 + y * 0.067 + hash(seed + 6) * 0.56
        };
        let light = 0.5 + 0.5 * (a - 1.6).cos();
        let fade = (h * 13.0).min(1.0) * ((1.0 - h) * 7.0).min(1.0);
        let alpha = strength * fade * (0.13 + 0.23 * hash(seed + 7));
        let color = if ground {
            [
                0.19 + light * 0.13,
                0.16 + light * 0.11,
                0.12 + light * 0.10,
                alpha,
            ]
        } else {
            [
                0.040 + light * 0.23,
                0.058 + light * 0.24,
                0.061 + light * 0.23,
                alpha,
            ]
        };
        particles.push((
            (position - view.translation).length_squared(),
            position,
            size,
            color,
        ));
    }
    particles.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut positions = Vec::with_capacity(particles.len() * 4);
    let mut colors = Vec::with_capacity(particles.len() * 4);
    for (_, center, size, color) in particles {
        let x = right * size;
        let y = up * (size * 0.48);
        positions.extend(
            [
                center - x + y,
                center + x + y,
                center + x - y,
                center - x - y,
            ]
            .map(|p| p.to_array()),
        );
        colors.extend([color; 4]);
    }
    if let Some(mut mesh) = meshes.get_mut(&handle.0) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    }
}
