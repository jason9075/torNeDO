//! Background connection to the cloth simulation server. Only complete frames cross into Bevy.

use std::{
    env, fs,
    io::{self, Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[default]
    Nedo,
    Xpbd,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nedo => "NeDO",
            Self::Xpbd => "XPBD",
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::Nedo => Self::Xpbd,
            Self::Xpbd => Self::Nedo,
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Nedo => 1,
            Self::Xpbd => 2,
        }
    }

    fn decode(code: u8) -> io::Result<Self> {
        match code {
            1 => Ok(Self::Nedo),
            2 => Ok(Self::Xpbd),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unknown cloth backend",
            )),
        }
    }
}

#[derive(Deserialize)]
pub struct ObjectMesh {
    pub name: String,
    pub vertices: usize,
    pub indices: Vec<u32>,
    pub colors: Vec<[f32; 3]>,
}

#[derive(Deserialize)]
pub struct Topology {
    pub tree_scale: f32,
    pub backend: Backend,
    pub device: String,
    pub objects: Vec<ObjectMesh>,
}

pub struct Frame {
    pub time: f32,
    pub center: Vec3,
    pub strength: f32,
    pub ms: f32,
    pub backend: Backend,
    pub cuda: bool,
    pub status: Vec<u8>,
    pub positions: Vec<[f32; 3]>,
}

#[derive(Clone, Copy, Default)]
pub struct Input {
    pub enabled: bool,
    pub intensity: f32,
    pub reset: bool,
    pub backend: Option<Backend>,
}

#[derive(Default)]
pub struct Shared {
    pub topology: Option<Topology>,
    pub latest: Option<Frame>,
    pub switch_result: Option<Result<(), String>>,
    pub input: Input,
    pub error: Option<String>,
}

#[derive(Resource)]
pub struct Link(pub Arc<Mutex<Shared>>);

#[derive(Resource)]
pub struct Server {
    child: Child,
    socket: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.socket);
    }
}

pub fn start(app: &mut App) {
    let shared = Arc::new(Mutex::new(Shared::default()));
    app.insert_resource(Link(shared.clone()));
    match launch() {
        Ok(server) => {
            let socket = server.socket.clone();
            app.insert_resource(server);
            thread::spawn(move || {
                if let Err(error) = run(&socket, &shared) {
                    shared.lock().unwrap().error =
                        Some(format!("Simulation disconnected · {error}"));
                }
            });
        }
        Err(error) => {
            shared.lock().unwrap().error = Some(format!("Could not start physics server · {error}"))
        }
    }
}

fn launch() -> io::Result<Server> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let local = root.join("nedo");
    let default_nedo = if local.is_dir() {
        local
    } else {
        root.with_file_name("nedo-physics").join("nedo")
    };
    let nedo = env::var_os("NEDO_ROOT")
        .map(PathBuf::from)
        .unwrap_or(default_nedo);
    let python = env::var_os("NEDO_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| nedo.join(".venv/bin/python"));
    let socket = env::temp_dir().join(format!("tornedo-{}.sock", std::process::id()));
    let child = Command::new(&python)
        .arg(root.join("sim/server.py"))
        .arg("--socket")
        .arg(&socket)
        .stdin(Stdio::null())
        .spawn()
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", python.display())))?;
    Ok(Server { child, socket })
}

fn connect(path: &Path) -> io::Result<UnixStream> {
    let start = Instant::now();
    loop {
        match UnixStream::connect(path) {
            Ok(stream) => return Ok(stream),
            Err(error) if start.elapsed() >= Duration::from_secs(90) => return Err(error),
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
}

fn run(path: &Path, shared: &Arc<Mutex<Shared>>) -> io::Result<()> {
    let mut stream = connect(path)?;
    stream.set_read_timeout(Some(Duration::from_secs(90)))?;
    let mut length = [0; 4];
    stream.read_exact(&mut length)?;
    let mut topology_bytes = vec![0; u32::from_le_bytes(length) as usize];
    stream.read_exact(&mut topology_bytes)?;
    let topology: Topology = serde_json::from_slice(&topology_bytes)?;
    let count = topology.objects.len();
    let vertices: usize = topology.objects.iter().map(|mesh| mesh.vertices).sum();
    shared.lock().unwrap().topology = Some(topology);

    const HEADER: usize = 24;
    let mut bytes = vec![0; HEADER + count + vertices * 12];
    let period = Duration::from_secs_f64(1.0 / 60.0);
    loop {
        let start = Instant::now();
        let input = {
            let mut shared = shared.lock().unwrap();
            let copy = shared.input;
            shared.input.reset = false;
            shared.input.backend = None;
            copy
        };
        let mut request = [
            u8::from(input.enabled),
            u8::from(input.reset),
            input.backend.map_or(0, Backend::code),
            0,
            0,
            0,
            0,
        ];
        request[3..].copy_from_slice(&input.intensity.to_le_bytes());
        stream.write_all(&request)?;
        stream.read_exact(&mut bytes)?;

        let f32_at = |offset| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let frame = Frame {
            time: f32_at(0),
            center: Vec3::new(f32_at(4), 0.0, f32_at(8)),
            strength: f32_at(12),
            ms: f32_at(16),
            backend: Backend::decode(bytes[20])?,
            cuda: bytes[21] != 0,
            status: bytes[HEADER..HEADER + count].to_vec(),
            positions: (HEADER + count..bytes.len())
                .step_by(12)
                .map(|i| [f32_at(i), f32_at(i + 4), f32_at(i + 8)])
                .collect(),
        };
        let error_length = u16::from_le_bytes([bytes[22], bytes[23]]) as usize;
        let mut error = vec![0; error_length];
        stream.read_exact(&mut error)?;
        {
            let mut shared = shared.lock().unwrap();
            if let Some(requested) = input.backend {
                shared.switch_result = Some(if !error.is_empty() {
                    Err(String::from_utf8_lossy(&error).into_owned())
                } else if frame.backend != requested {
                    Err("The server kept the current solver.".into())
                } else {
                    Ok(())
                });
            }
            shared.latest = Some(frame);
        }
        thread::sleep(period.saturating_sub(start.elapsed()));
    }
}

pub fn watch_server(mut server: Option<ResMut<Server>>, link: Res<Link>) {
    let Some(server) = server.as_mut() else {
        return;
    };
    if let Ok(Some(status)) = server.child.try_wait() {
        let mut shared = link.0.lock().unwrap();
        if shared.error.is_none() {
            shared.error = Some(format!(
                "Physics server exited ({status}). See terminal output."
            ));
        }
    }
}
