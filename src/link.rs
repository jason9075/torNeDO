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

pub const SIM_HZ: u32 = 60;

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
    pub vertices: usize,
    pub indices: Vec<u32>,
    pub colors: Vec<[f32; 3]>,
}

#[derive(Deserialize)]
pub struct Topology {
    pub tree_scale: f32,
    pub backend: Backend,
    pub device: String,
    pub debug: DebugTopology,
    pub objects: Vec<ObjectMesh>,
}

#[derive(Deserialize)]
pub struct DebugTopology {
    pub arena_half_width: f32,
    pub arena_ceiling: f32,
    pub tree_vertices: Vec<[f32; 3]>,
    pub tree_edges: Vec<[usize; 2]>,
    pub wind_samples: Vec<[f32; 3]>,
}

#[derive(Clone, Copy)]
pub struct WindSettings {
    pub strength: u8,
    pub circulation: u8,
    pub inflow: u8,
    pub updraft: u8,
    pub gusts: u8,
}

impl WindSettings {
    pub const MAX_PERCENT: u8 = 150;

    pub fn is_calm(self) -> bool {
        self.strength == 0 || (self.circulation == 0 && self.inflow == 0 && self.updraft == 0)
    }
}

impl Default for WindSettings {
    fn default() -> Self {
        Self {
            strength: 100,
            circulation: 100,
            inflow: 100,
            updraft: 100,
            gusts: 100,
        }
    }
}

pub struct Frame {
    pub time: f32,
    pub center: Vec3,
    pub strength: f32,
    pub ms: f32,
    pub backend: Backend,
    pub cuda: bool,
    pub positions: Vec<[f32; 3]>,
    pub wind_velocities: Vec<Vec3>,
}

#[derive(Clone, Copy, Default)]
pub struct Input {
    pub enabled: bool,
    pub wind: WindSettings,
    pub show_wind: bool,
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
    /// Replies received since connecting, and the latest request-to-reply time.
    pub ticks: u64,
    pub round_trip_ms: f32,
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

impl Server {
    pub fn connect(&mut self) -> io::Result<(Connection, Topology)> {
        let stream = connect(&self.socket, || {
            if let Some(status) = self.child.try_wait()? {
                return Err(io::Error::other(format!(
                    "Physics server exited ({status})"
                )));
            }
            Ok(())
        })?;
        Connection::open(stream)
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
                if let Err(error) =
                    connect(&socket, || Ok(())).and_then(|stream| run(stream, &shared))
                {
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

pub fn launch() -> io::Result<Server> {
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

fn connect(
    path: &Path,
    mut check_server: impl FnMut() -> io::Result<()>,
) -> io::Result<UnixStream> {
    let start = Instant::now();
    loop {
        match UnixStream::connect(path) {
            Ok(stream) => return Ok(stream),
            Err(error) if start.elapsed() >= Duration::from_secs(90) => return Err(error),
            Err(_) => {
                check_server()?;
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

const HEADER: usize = 24;

pub struct Connection {
    stream: UnixStream,
    frame_bytes: Vec<u8>,
    samples: Vec<u8>,
}

impl Connection {
    fn open(mut stream: UnixStream) -> io::Result<(Self, Topology)> {
        stream.set_read_timeout(Some(Duration::from_secs(90)))?;
        let mut length = [0; 4];
        stream.read_exact(&mut length)?;
        let mut topology_bytes = vec![0; u32::from_le_bytes(length) as usize];
        stream.read_exact(&mut topology_bytes)?;
        let topology: Topology = serde_json::from_slice(&topology_bytes)?;
        let vertices: usize = topology.objects.iter().map(|mesh| mesh.vertices).sum();
        let sample_count = topology.debug.wind_samples.len();
        let connection = Self {
            stream,
            frame_bytes: vec![0; HEADER + vertices * 12],
            samples: vec![0; sample_count * 12],
        };
        Ok((connection, topology))
    }

    pub fn request(&mut self, input: Input) -> io::Result<(Frame, Vec<u8>)> {
        let request = [
            u8::from(input.enabled),
            u8::from(input.reset),
            input.backend.map_or(0, Backend::code),
            u8::from(input.show_wind),
            input.wind.strength,
            input.wind.circulation,
            input.wind.inflow,
            input.wind.updraft,
            input.wind.gusts,
        ];
        self.stream.write_all(&request)?;
        self.stream.read_exact(&mut self.frame_bytes)?;

        let bytes = &self.frame_bytes;
        let f32_at = |offset| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let positions = bytes[HEADER..]
            .as_chunks::<12>()
            .0
            .iter()
            .map(decode_xyz)
            .collect();
        let wind_velocities = if input.show_wind {
            self.stream.read_exact(&mut self.samples)?;
            self.samples
                .as_chunks::<12>()
                .0
                .iter()
                .map(|sample| Vec3::from_array(decode_xyz(sample)))
                .collect()
        } else {
            Vec::new()
        };
        let frame = Frame {
            time: f32_at(0),
            center: Vec3::new(f32_at(4), 0.0, f32_at(8)),
            strength: f32_at(12),
            ms: f32_at(16),
            backend: Backend::decode(bytes[20])?,
            cuda: bytes[21] != 0,
            positions,
            wind_velocities,
        };
        let error_length = u16::from_le_bytes([bytes[22], bytes[23]]) as usize;
        let mut error = vec![0; error_length];
        self.stream.read_exact(&mut error)?;
        Ok((frame, error))
    }
}

fn run(stream: UnixStream, shared: &Arc<Mutex<Shared>>) -> io::Result<()> {
    let (mut connection, topology) = Connection::open(stream)?;
    shared.lock().unwrap().topology = Some(topology);
    let period = Duration::from_secs_f64(1.0 / f64::from(SIM_HZ));
    loop {
        let start = Instant::now();
        let input = {
            let mut shared = shared.lock().unwrap();
            let copy = shared.input;
            shared.input.reset = false;
            shared.input.backend = None;
            copy
        };
        let (frame, error) = connection.request(input)?;
        let round_trip_ms = start.elapsed().as_secs_f32() * 1000.0;
        {
            let mut shared = shared.lock().unwrap();
            shared.ticks += 1;
            shared.round_trip_ms = round_trip_ms;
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

fn decode_xyz(bytes: &[u8; 12]) -> [f32; 3] {
    let (axes, _) = bytes.as_chunks::<4>();
    std::array::from_fn(|axis| f32::from_le_bytes(axes[axis]))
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
