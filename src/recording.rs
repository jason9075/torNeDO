//! Render fixed simulation steps to a video without opening a window.

use std::{
    error::Error,
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, mpsc::RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

use bevy::{
    asset::VisitAssetDependencies,
    camera::RenderTarget,
    light::Skybox,
    prelude::*,
    render::{
        RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{CapturedScreenshots, Screenshot},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

use crate::{
    CameraView, ViewCamera, apply_frame, environment, link, load_topology, scene_app, storm,
};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
const TICKS_PER_FRAME: u32 = 2;
const FPS: u32 = link::SIM_HZ / TICKS_PER_FRAME;
const DEFAULT_SECONDS: u32 = 12;
const USAGE: &str = "Usage: tornedo [--record OUTPUT.mp4 [SECONDS] [--wind-off-at SECONDS]]";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub fn run(args: &[OsString]) -> Result<()> {
    if args == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    let [option, output, options @ ..] = args else {
        return Err(USAGE.into());
    };
    if option != "--record" {
        return Err(USAGE.into());
    }
    let output = Path::new(output);
    if output.extension() != Some(OsStr::new("mp4")) {
        return Err("Recording output must end in .mp4".into());
    }
    let (duration, wind_off) = match options {
        [duration @ .., flag, value] if flag == "--wind-off-at" => (duration, Some(value)),
        _ => (options, None),
    };
    let seconds = match duration {
        [] => Some(DEFAULT_SECONDS),
        [value] => value.to_str().and_then(|value| value.parse::<u32>().ok()),
        _ => return Err(USAGE.into()),
    }
    .filter(|&seconds| seconds > 0 && seconds.checked_mul(FPS).is_some())
    .ok_or("Recording duration must be a positive whole number of seconds")?;
    let wind_off_at = wind_off
        .map(|value| {
            value
                .to_str()
                .and_then(|value| value.parse::<u32>().ok())
                .filter(|&cutoff| cutoff > 0 && cutoff < seconds)
                .ok_or("--wind-off-at must be a whole number of seconds within the recording")
        })
        .transpose()?;
    record(output, seconds * FPS, wind_off_at)
}

fn record(output: &Path, frames: u32, wind_off_at: Option<u32>) -> Result<()> {
    let mut encoder = Encoder::start(output)?;
    let mut server = link::launch()?;
    let (mut connection, topology) = server.connect()?;
    let (first, _) = connection.request(link::Input::default())?;
    println!(
        "Recording {} at {WIDTH}×{HEIGHT}, {FPS} fps",
        first.backend.label()
    );
    if let Some(second) = wind_off_at {
        println!("Wind will turn off at {second} simulated seconds");
    }
    let shared = Arc::new(Mutex::new(link::Shared {
        topology: Some(topology),
        latest: Some(first),
        ..default()
    }));

    let mut app = scene_app(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    );
    app.insert_resource(CameraView::from_preset(
        Vec3::new(0.0, 3.25, 0.0),
        16.0,
        0.24,
        -0.18,
        false,
    ))
    .insert_resource(link::Link(shared.clone()))
    .add_systems(Update, (load_topology, apply_frame, storm::animate).chain());
    app.finish();
    app.cleanup();

    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            WIDTH,
            HEIGHT,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    app.add_systems(Startup, {
        let target = target.clone();
        (move |mut commands: Commands, camera: Single<Entity, With<ViewCamera>>| {
            commands
                .entity(*camera)
                .insert(RenderTarget::from(target.clone()));
        })
        .after(crate::setup)
    });
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        app.update();
        if scene_ready(app.world_mut()) {
            break;
        }
        if Instant::now() >= deadline {
            return Err("Timed out loading the recording scene".into());
        }
        thread::sleep(Duration::from_millis(5));
    }
    // Let the renderer extract the ready materials and generate the environment map.
    for _ in 0..3 {
        app.update();
    }

    let mut input = link::Input {
        enabled: true,
        ..default()
    };
    let wind_off_tick = wind_off_at.map(|second| u64::from(second) * u64::from(link::SIM_HZ));
    let mut tick = 0;
    let mut advance = || {
        tick += 1;
        if wind_off_tick == Some(tick) {
            input.wind.strength = 0;
        }
        connection.request(input).map(|(frame, _)| frame)
    };
    for index in 0..frames {
        if index > 0 {
            for _ in 1..TICKS_PER_FRAME {
                advance()?;
            }
            shared.lock().unwrap().latest = Some(advance()?);
        }
        encoder.write_frame(&capture(&mut app, &target)?)?;
        if (index + 1) % FPS == 0 {
            println!("Recorded {}/{} seconds", (index + 1) / FPS, frames / FPS);
        }
    }
    encoder.finish(output)?;
    println!("Saved {}", output.display());
    Ok(())
}

fn scene_ready(world: &mut World) -> bool {
    let bark = world.resource::<environment::BarkMaterial>().0.id();
    if !world
        .query::<&MeshMaterial3d<StandardMaterial>>()
        .iter(world)
        .any(|material| material.0.id() == bark)
    {
        return false;
    }
    let sky = world
        .query::<&Skybox>()
        .single(world)
        .ok()
        .and_then(|sky| sky.image.clone());
    let images = world.resource::<Assets<Image>>();
    sky.is_some_and(|sky| images.contains(sky.id()))
        && world
            .resource::<Assets<StandardMaterial>>()
            .iter()
            .all(|(_, material)| {
                let mut loaded = true;
                material.visit_dependencies(&mut |image| {
                    loaded &= images.contains(image.typed::<Image>())
                });
                loaded
            })
}

fn capture(app: &mut App, target: &Handle<Image>) -> Result<Vec<u8>> {
    let entity = app
        .world_mut()
        .spawn(Screenshot::image(target.clone()))
        .id();
    app.update();
    let deadline = Instant::now() + Duration::from_secs(30);
    let device = app.world().resource::<RenderDevice>();
    let screenshots = app
        .world()
        .resource::<CapturedScreenshots>()
        .lock()
        .unwrap();
    let image = loop {
        device.wgpu_device().poll(PollType::Poll)?;
        match screenshots.recv_timeout(Duration::from_millis(1)) {
            Ok((captured, image)) if captured == entity => break image,
            Ok(_) => continue,
            Err(RecvTimeoutError::Timeout) if Instant::now() < deadline => continue,
            Err(error) => {
                return Err(format!("Could not capture the rendered frame: {error}").into());
            }
        }
    };
    drop(screenshots);
    app.world_mut().despawn(entity);
    match image.data {
        Some(data) if data.len() == (WIDTH * HEIGHT * 4) as usize => Ok(data),
        _ => Err("The renderer returned an incomplete video frame".into()),
    }
}

struct TemporaryVideo(PathBuf);

impl Drop for TemporaryVideo {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Encoder {
    child: Child,
    temporary: TemporaryVideo,
}

impl Encoder {
    fn start(output: &Path) -> Result<Self> {
        if output.try_exists()? {
            return Err(format!("Recording already exists at {}", output.display()).into());
        }
        let temporary = std::path::absolute(output)?
            .with_file_name(format!(".tornedo-{}.mp4", std::process::id()));
        File::create_new(&temporary)?;
        let temporary = TemporaryVideo(temporary);
        let child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgba",
            ])
            .args([
                "-video_size",
                &format!("{WIDTH}x{HEIGHT}"),
                "-framerate",
                &FPS.to_string(),
                "-i",
                "pipe:0",
            ])
            .args([
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(&temporary.0)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|error| match error.kind() {
                ErrorKind::NotFound => "Offline recording requires ffmpeg on PATH".to_owned(),
                _ => format!("Could not start ffmpeg: {error}"),
            })?;
        Ok(Self { child, temporary })
    }

    fn write_frame(&mut self, frame: &[u8]) -> Result<()> {
        let stdin = self.child.stdin.as_mut().expect("ffmpeg has piped stdin");
        stdin
            .write_all(frame)
            .map_err(|error| format!("Could not send a frame to ffmpeg: {error}"))?;
        Ok(())
    }

    fn finish(mut self, output: &Path) -> Result<()> {
        let status = self.child.wait()?;
        if !status.success() {
            return Err(format!("ffmpeg exited with {status}").into());
        }
        fs::hard_link(&self.temporary.0, output)?;
        Ok(())
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
