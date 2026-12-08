//! Spiraling wind curves around the vortex.
//!
//! The curve mesh is built once at startup: ribbons following rising helices
//! around the funnel, plus wide low sweeps along the ground. Each frame only
//! moves the entity to the storm center, spins it with the storm clock, and
//! sets the material's opacity from the wind strength.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::SceneState;

/// Curves wrapping the main funnel.
const FUNNEL_CURVES: u32 = 64;
/// Wide, low curves sweeping along the ground around the base.
const GROUND_CURVES: u32 = 20;
const CURVES: u32 = FUNNEL_CURVES + GROUND_CURVES;
/// Points along each curve; the ribbon has two vertices per point.
const POINTS: usize = 28;
/// Rotation speed of the curve set around the trunk (rad/s).
const SPIN: f32 = 1.6;

#[derive(Component)]
pub struct Funnel;

fn hash(mut n: u32) -> f32 {
    n = n.wrapping_add(0x9e37_79b9);
    n = (n ^ (n >> 16)).wrapping_mul(0x85eb_ca6b);
    n = (n ^ (n >> 13)).wrapping_mul(0xc2b2_ae35);
    ((n ^ (n >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Funnel radius at height `y`, widening toward the top.
fn funnel_radius(y: f32) -> f32 {
    0.66 + 0.11 * y + 0.016 * y * y
}

/// Appends one ribbon, centered on the storm axis, to the mesh buffers.
fn push_curve(index: u32, positions: &mut Vec<[f32; 3]>, colors: &mut Vec<[f32; 4]>) {
    let ground = index >= FUNNEL_CURVES;
    let r = |k: u32| hash(index * 17 + k);
    let (head_y, rise, scale, arc, width) = if ground {
        (
            0.08 + 0.4 * r(3),
            0.05,
            1.5 + 2.6 * r(5),
            1.4 + 1.6 * r(6),
            0.05 + 0.05 * r(7),
        )
    } else {
        let y = 0.4 + 7.6 * r(3);
        (
            y,
            0.25 + 0.35 * r(8),
            0.55 + 0.6 * r(5),
            2.0 + 2.6 * r(6),
            0.045 + 0.06 * r(7),
        )
    };
    let head_angle = r(9) * TAU;
    let wobble_phase = r(10) * TAU;
    let points: Vec<Vec3> = (0..POINTS)
        .map(|k| {
            let s = k as f32 / (POINTS - 1) as f32;
            let y = (head_y - s * rise).max(0.04);
            let radius = if ground {
                scale
            } else {
                funnel_radius(y) * scale
            };
            // The set spins toward decreasing angle, so the trail sits at larger angles.
            let angle = head_angle + s * arc + y * 0.29;
            let wobble = 0.06 * (s * 7.0 + wobble_phase).sin();
            Vec3::new(angle.cos() * radius, y + wobble, angle.sin() * radius)
        })
        .collect();
    let alpha = 0.35 + 0.35 * r(11);
    let tint = 0.7 + 0.25 * r(12);
    for (k, &p) in points.iter().enumerate() {
        let s = k as f32 / (POINTS - 1) as f32;
        let tangent = points[(k + 1).min(POINTS - 1)] - points[k.saturating_sub(1)];
        // Ribbon width lies across the helix, mostly vertical, so the curves
        // read well from the side views the camera uses.
        let outward = Vec3::new(p.x, 0.0, p.z).normalize_or(Vec3::X);
        let side = tangent.cross(outward).normalize_or(Vec3::Y);
        // Thick bright head tapering to a thin faint tail.
        let half = side * (width * (1.0 - s).powf(0.6) * (s * 10.0).clamp(0.25, 1.0));
        positions.push((p - half).to_array());
        positions.push((p + half).to_array());
        let fade = alpha * (1.0 - s).powf(1.3) * (s * 14.0).min(1.0);
        colors.extend([[tint * 0.93, tint * 0.97, tint, fade]; 2]);
    }
}

pub fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let vertices = CURVES as usize * POINTS * 2;
    let mut positions = Vec::with_capacity(vertices);
    let mut colors = Vec::with_capacity(vertices);
    let mut uv = Vec::with_capacity(vertices);
    let mut indices = Vec::with_capacity(CURVES as usize * (POINTS - 1) * 6);
    for curve in 0..CURVES {
        push_curve(curve, &mut positions, &mut colors);
        for k in 0..POINTS {
            let u = k as f32 / (POINTS - 1) as f32;
            uv.extend_from_slice(&[[u, 0.0], [u, 1.0]]);
        }
        let base = curve * POINTS as u32 * 2;
        for k in 0..POINTS as u32 - 1 {
            let a = base + k * 2;
            indices.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; vertices])
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(indices));
    // Soft falloff across the ribbon width, constant along its length.
    let mut pixels = Vec::with_capacity(4 * 4 * 64);
    for y in 0..64 {
        let v = y as f32 / 31.5 - 1.0;
        let alpha = ((1.0 - v * v).max(0.0).powf(1.5) * 255.0) as u8;
        for _ in 0..4 {
            pixels.extend_from_slice(&[255, 255, 255, alpha]);
        }
    }
    let texture = images.add(Image::new(
        Extent3d {
            width: 4,
            height: 64,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    ));
    commands.spawn((
        Funnel,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgba(1.0, 1.0, 1.0, 0.0),
            base_color_texture: Some(texture),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            cull_mode: None,
            fog_enabled: false,
            ..default()
        })),
        Transform::default(),
        NotShadowCaster,
        NoFrustumCulling,
        Visibility::Hidden,
    ));
}

pub fn animate(
    scene: Res<SceneState>,
    mut funnel: Single<
        (
            &MeshMaterial3d<StandardMaterial>,
            &mut Transform,
            &mut Visibility,
        ),
        With<Funnel>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let (material, transform, visibility) = &mut *funnel;
    let strength = scene.strength;
    if scene.applied_wind().is_calm() || strength < 0.015 {
        **visibility = Visibility::Hidden;
        return;
    }
    **visibility = Visibility::Inherited;
    transform.translation = scene.center;
    transform.rotation = Quat::from_rotation_y((SPIN * scene.elapsed) % TAU);
    // Touch the material only when the opacity visibly changes.
    let alpha = (strength.min(1.0) * 50.0).round() / 50.0;
    let current = materials.get(&material.0).map(|m| m.base_color.alpha());
    if current.is_some_and(|a| (a - alpha).abs() > f32::EPSILON)
        && let Some(mut m) = materials.get_mut(&material.0)
    {
        m.base_color.set_alpha(alpha);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_have_finite_vertices() {
        let (mut positions, mut colors) = (Vec::new(), Vec::new());
        for curve in 0..CURVES {
            push_curve(curve, &mut positions, &mut colors);
        }
        assert_eq!(positions.len(), CURVES as usize * POINTS * 2);
        assert!(positions.iter().flatten().all(|v| v.is_finite()));
        assert!(colors.iter().all(|c| (0.0..=1.0).contains(&c[3])));
    }
}
