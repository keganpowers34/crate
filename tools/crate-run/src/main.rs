// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Runs a crate machine from the command line, for development.
//!
//! The serial console is the terminal: what the guest prints comes out on
//! stdout, and stdin (in raw mode when it is a terminal) goes to the guest.
//! Ctrl-A then x stops the machine; Ctrl-A twice sends one Ctrl-A.

use std::io::{Read, Write};
use std::net::Ipv4Addr;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate_core::display::Mode;
use crate_core::log::Level;
use crate_core::run::StopReason;
use crate_core::{Error, Result};
use crate_host::disk::FileDisk;
use crate_host::slirp::{PortForward, UserNet};
use crate_virt::{
    ConsoleConfig, ConsoleKind, DisplayConfig, InputConfig, NetworkConfig, VirtConfig, VirtMachine,
};
use crate_vnc::VncServer;

const USAGE: &str = "\
usage: crate-run --kernel IMAGE [options]

  --kernel PATH            arm64 Linux Image, raw or gzip-compressed
  --initrd PATH            initial ramdisk
  --initrd-prefix PATH     an archive loaded before the initrd; repeatable
  --cmdline STRING         kernel command line (default: console=ttyAMA0)
  --disk PATH[,ro]         a virtio disk; repeat for vdb, vdc, ...
  --cpus N                 default 1
  --memory MIB             default 1024
  --net                    user-mode networking (10.0.2.15, host 10.0.2.2)
  --forward [udp:|tcp:][ADDR:]HOSTPORT:GUESTPORT
                           forward a host port into the guest (implies --net;
                           ADDR defaults to 127.0.0.1)
  --virtio-console PATH    a virtio console (hvc0) on a Unix socket at PATH
  --display 2d|virgl|venus a virtio-gpu screen, with a keyboard and a tablet;
                           virgl renders the guest's OpenGL ES on the host's
                           GPU (falls back to 2d if it cannot start); venus
                           adds Vulkan through Venus (falls back to virgl)
  --modes WxH[,WxH...]     the display's modes, the preferred first (default
                           1024x768,640x480,800x600,1280x960)
  --vnc PATH               a VNC server for the display on a Unix socket
  --vnc-tcp ADDR:PORT      a VNC server on a TCP port (no authentication: keep
                           it on 127.0.0.1)
  --balloon                a virtio balloon with free page reporting: RAM the
                           guest frees goes back to the host
  --balloon-target MIB@SECS[,MIB@SECS...]
                           ask the guest for MIB of its RAM SECS seconds after
                           start (implies --balloon; 0 gives it all back)
  --balloon-stats SECS     print the balloon's counters every SECS seconds
  --dump-dtb PATH          write the device tree to PATH and exit (as text if
                           PATH ends in .dts)
  --jit-cache PATH         keep translations in PATH from one run to the next
                           (jit; key in PATH.key; CRATE_JIT_PCACHE=0 turns it off)
  --code-mib N             all CPUs' translated code in one region of N MiB,
                           cut into equal parts, as an app on iOS runs them
                           (jit; default: a region of its own for each CPU)
  --log LEVEL              error, warn, info (default) or debug

The serial console (ttyAMA0) is this terminal. Ctrl-A x quits.";

struct Args {
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    initrd_prefix: Vec<PathBuf>,
    cmdline: String,
    disks: Vec<(PathBuf, bool)>,
    cpus: usize,
    memory_mib: u64,
    net: bool,
    forwards: Vec<PortForward>,
    virtio_console: Option<PathBuf>,
    display: Option<Gpu>,
    modes: Vec<Mode>,
    vnc: Option<PathBuf>,
    vnc_tcp: Option<std::net::SocketAddr>,
    dump_dtb: Option<PathBuf>,
    log: Level,
    raw: bool,
    jit_cache: Option<PathBuf>,
    code_mib: Option<usize>,
    backend: Backend,
    balloon: bool,
    /// (MiB, seconds after start)
    balloon_targets: Vec<(u64, f64)>,
    balloon_stats: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gpu {
    TwoD,
    Virgl,
    Venus,
}

fn parse_modes(spec: &str) -> std::result::Result<Vec<Mode>, String> {
    spec.split(',')
        .map(|m| {
            let (w, h) = m
                .split_once('x')
                .ok_or_else(|| format!("--modes: {m} is not WxH"))?;
            let n = |v: &str| {
                v.parse::<u32>()
                    .ok()
                    .filter(|&v| (16..=4095).contains(&v))
                    .ok_or_else(|| format!("--modes: {m} is not WxH from 16 to 4095"))
            };
            Ok(Mode::new(n(w)?, n(h)?))
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    /// Apple's Hypervisor framework (macOS, the default there).
    Hvf,
    /// The translator.
    Jit,
}

fn parse_forward(spec: &str) -> std::result::Result<PortForward, String> {
    let (udp, rest) = match spec.split_once(':') {
        Some(("udp", rest)) => (true, rest),
        Some(("tcp", rest)) => (false, rest),
        _ => (false, spec),
    };
    let parts: Vec<&str> = rest.split(':').collect();
    let (addr, host, guest) = match parts.as_slice() {
        [host, guest] => ("127.0.0.1", *host, *guest),
        [addr, host, guest] => (*addr, *host, *guest),
        _ => {
            return Err(format!(
                "--forward {spec}: expected [ADDR:]HOSTPORT:GUESTPORT"
            ));
        }
    };
    let port = |p: &str| {
        p.parse::<u16>()
            .map_err(|_| format!("--forward {spec}: bad port {p}"))
    };
    Ok(PortForward {
        udp,
        host_addr: addr
            .parse::<Ipv4Addr>()
            .map_err(|_| format!("--forward {spec}: bad address {addr}"))?,
        host_port: port(host)?,
        guest_port: port(guest)?,
    })
}

fn parse(mut it: impl Iterator<Item = String>) -> std::result::Result<Args, String> {
    let mut args = Args {
        kernel: PathBuf::new(),
        initrd: None,
        initrd_prefix: Vec::new(),
        cmdline: "console=ttyAMA0".into(),
        disks: Vec::new(),
        cpus: 1,
        memory_mib: 1024,
        net: false,
        forwards: Vec::new(),
        virtio_console: None,
        display: None,
        modes: crate_virt::DEFAULT_MODES.to_vec(),
        vnc: None,
        vnc_tcp: None,
        dump_dtb: None,
        log: Level::Info,
        raw: false,
        jit_cache: None,
        code_mib: None,
        balloon: false,
        balloon_targets: Vec::new(),
        balloon_stats: None,
        backend: if cfg!(target_os = "macos") {
            Backend::Hvf
        } else {
            Backend::Jit
        },
    };
    let mut kernel = None;
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--kernel" => kernel = Some(PathBuf::from(value()?)),
            "--initrd" => args.initrd = Some(value()?.into()),
            "--initrd-prefix" => args.initrd_prefix.push(value()?.into()),
            "--cmdline" => args.cmdline = value()?,
            "--disk" => {
                let v = value()?;
                match v.strip_suffix(",ro") {
                    Some(path) => args.disks.push((path.into(), true)),
                    None => args.disks.push((v.into(), false)),
                }
            }
            "--cpus" => args.cpus = value()?.parse().map_err(|_| "--cpus needs a number")?,
            "--memory" => {
                args.memory_mib = value()?
                    .parse()
                    .map_err(|_| "--memory needs a number of MiB")?
            }
            "--net" => args.net = true,
            "--balloon" => args.balloon = true,
            "--balloon-target" => {
                for step in value()?.split(',') {
                    let parsed = step.split_once('@').and_then(|(mib, secs)| {
                        Some((mib.parse::<u64>().ok()?, secs.parse::<f64>().ok()?))
                    });
                    args.balloon_targets.push(
                        parsed
                            .ok_or_else(|| format!("--balloon-target: {step} is not MIB@SECS"))?,
                    );
                }
                args.balloon = true;
            }
            "--balloon-stats" => {
                args.balloon_stats = Some(
                    value()?
                        .parse::<f64>()
                        .ok()
                        .filter(|&s| s > 0.0)
                        .ok_or("--balloon-stats needs a number of seconds")?,
                );
                args.balloon = true;
            }
            "--raw" => args.raw = true,
            "--jit-cache" => args.jit_cache = Some(value()?.into()),
            "--code-mib" => {
                args.code_mib = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--code-mib needs a number of MiB")?,
                )
            }
            "--backend" => {
                args.backend = match value()?.as_str() {
                    "hvf" => Backend::Hvf,
                    "jit" => Backend::Jit,
                    other => return Err(format!("--backend {other}: expected hvf or jit")),
                }
            }
            "--forward" => args.forwards.push(parse_forward(&value()?)?),
            "--virtio-console" => args.virtio_console = Some(value()?.into()),
            "--display" => {
                args.display = Some(match value()?.as_str() {
                    "2d" => Gpu::TwoD,
                    "virgl" => Gpu::Virgl,
                    "venus" => Gpu::Venus,
                    other => {
                        return Err(format!("--display {other}: expected 2d, virgl or venus"));
                    }
                })
            }
            "--modes" => args.modes = parse_modes(&value()?)?,
            "--vnc" => args.vnc = Some(value()?.into()),
            "--vnc-tcp" => {
                let v = value()?;
                args.vnc_tcp = Some(
                    v.parse()
                        .map_err(|_| format!("--vnc-tcp {v}: expected ADDR:PORT"))?,
                )
            }
            "--dump-dtb" => args.dump_dtb = Some(value()?.into()),
            "--log" => {
                args.log = match value()?.as_str() {
                    "error" => Level::Error,
                    "warn" => Level::Warn,
                    "info" => Level::Info,
                    "debug" => Level::Debug,
                    other => {
                        return Err(format!(
                            "--log {other}: expected error, warn, info or debug"
                        ));
                    }
                }
            }
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown option {other}")),
        }
    }
    args.kernel = kernel.ok_or("--kernel is required")?;
    if (args.vnc.is_some() || args.vnc_tcp.is_some()) && args.display.is_none() {
        return Err("--vnc needs --display".into());
    }
    args.net |= !args.forwards.is_empty();
    Ok(args)
}

/// The terminal in raw mode for as long as this lives.
struct RawTerminal(Option<libc::termios>);

impl RawTerminal {
    fn enter() -> Self {
        // SAFETY: isatty, tcgetattr and tcsetattr on stdin with a valid struct.
        unsafe {
            if libc::isatty(0) == 0 {
                return RawTerminal(None);
            }
            let mut saved: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut saved) != 0 {
                return RawTerminal(None);
            }
            let mut raw = saved;
            libc::cfmakeraw(&mut raw);
            libc::tcsetattr(0, libc::TCSANOW, &raw);
            RawTerminal(Some(saved))
        }
    }

    fn is_raw(&self) -> bool {
        self.0.is_some()
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        if let Some(saved) = &self.0 {
            // SAFETY: restores what tcgetattr returned.
            unsafe { libc::tcsetattr(0, libc::TCSANOW, saved) };
        }
    }
}

/// Offers `bytes` to a console until it has taken them all or the machine
/// has stopped.
fn feed(machine: &VirtMachine, console: usize, mut bytes: &[u8]) {
    while !bytes.is_empty() && !machine.board().run.is_stopped() {
        let n = machine.console_write(console, bytes);
        bytes = &bytes[n..];
        if n == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn stdin_thread(machine: Arc<VirtMachine>) {
    let mut stdin = std::io::stdin();
    let mut buf = [0u8; 256];
    let mut escape = false;
    loop {
        let n = match stdin.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        let mut out = Vec::with_capacity(n);
        for &b in &buf[..n] {
            if escape {
                escape = false;
                match b {
                    b'x' | b'X' => {
                        machine.kill();
                        return;
                    }
                    0x01 => out.push(0x01),
                    _ => {}
                }
            } else if b == 0x01 {
                escape = true;
            } else {
                out.push(b);
            }
        }
        feed(&machine, 0, &out);
    }
}

/// Serves a virtio console on a Unix socket, one client at a time.
fn serve_console(
    listener: UnixListener,
    client: Arc<Mutex<Option<UnixStream>>>,
    machine: Arc<VirtMachine>,
    index: usize,
) {
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let Ok(writer) = stream.try_clone() else {
            continue;
        };
        *client.lock().unwrap() = Some(writer);
        let mut buf = [0u8; 1024];
        while let Ok(n) = stream.read(&mut buf) {
            if n == 0 {
                break;
            }
            feed(&machine, index, &buf[..n]);
        }
        *client.lock().unwrap() = None;
    }
}

fn run(args: Args) -> Result<StopReason> {
    let mut disks: Vec<Arc<dyn crate_core::block::BlockBackend>> = Vec::new();
    for (path, read_only) in &args.disks {
        disks.push(Arc::new(FileDisk::open(path, *read_only)?));
    }
    let mut networks = Vec::new();
    if args.net {
        networks.push(NetworkConfig {
            backend: UserNet::new(args.forwards.clone())?,
            mac: None,
        });
    }

    let stdout: crate_virt::Output = Arc::new(|bytes: &[u8]| {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(bytes);
        let _ = out.flush();
    });
    let mut consoles = vec![ConsoleConfig {
        kind: ConsoleKind::Serial,
        output: stdout,
        input_ready: None,
    }];
    let hvc_client: Arc<Mutex<Option<UnixStream>>> = Arc::default();
    let hvc_listener = match &args.virtio_console {
        Some(path) => {
            let _ = std::fs::remove_file(path);
            let listener = UnixListener::bind(path)
                .map_err(|e| Error::io(format!("listening on {}", path.display()), e))?;
            let client = hvc_client.clone();
            consoles.push(ConsoleConfig {
                kind: ConsoleKind::Virtio,
                output: Arc::new(move |bytes: &[u8]| {
                    if let Some(stream) = client.lock().unwrap().as_mut() {
                        let _ = stream.write_all(bytes);
                    }
                }),
                input_ready: None,
            });
            Some(listener)
        }
        None => None,
    };

    // The screen goes to a VNC server, which has no clients, and so asks for
    // no frames, without --vnc.
    let mut displays = Vec::new();
    let vnc = args.display.map(|gpu| {
        let preferred = args.modes[0];
        let server = VncServer::new("crate", preferred.width, preferred.height);
        displays.push(DisplayConfig {
            modes: args.modes.clone(),
            sink: server.clone(),
            renderer: match gpu {
                Gpu::TwoD => None,
                Gpu::Virgl => Some(crate_host::virgl::factory()),
                Gpu::Venus => Some(crate_host::virgl::venus_factory()),
            },
            venus: gpu == Gpu::Venus,
        });
        server
    });

    // Fastmem (`CRATE_JIT_FASTMEM=1`, JIT only): set up before the RAM and
    // CPUs exist, as the app does through crate_config_set_jit_fastmem.
    let fastmem = matches!(args.backend, Backend::Jit)
        && crate_jit::fastmem_configure(
            std::env::var("CRATE_JIT_FASTMEM").is_ok_and(|v| v == "1"),
            args.cpus,
            args.memory_mib << 20,
        );
    let machine = Arc::new(VirtMachine::new(VirtConfig {
        cpus: args.cpus,
        memory: args.memory_mib << 20,
        kernel: args.kernel.clone(),
        raw_kernel: args.raw,
        initrd: args.initrd.clone(),
        initrd_prefix: args.initrd_prefix.clone(),
        cmdline: args.cmdline.clone(),
        disks,
        networks,
        consoles,
        displays,
        audio: None,
        balloon: args.balloon,
        fastmem,
        input: InputConfig {
            keyboard: args.display.is_some(),
            tablet: args.display.is_some(),
        },
    })?);

    if let (Some(server), Some(control)) = (&vnc, machine.display(0)) {
        server.attach(Arc::new(control.clone()), machine.input());
        if let Some(path) = &args.vnc {
            server.listen_unix(path)?;
        }
        if let Some(address) = args.vnc_tcp {
            server.listen_tcp(address)?;
        }
    }

    if let Some(path) = &args.dump_dtb {
        let blob = machine.device_tree();
        // A .dts name gets the tree as text, for hosts without dtc.
        let contents = if path.extension().is_some_and(|e| e == "dts") {
            crate_virt::fdt::parse(blob)
                .map_err(Error::Guest)?
                .to_dts()
                .into_bytes()
        } else {
            blob.to_vec()
        };
        std::fs::write(path, contents)
            .map_err(|e| Error::io(format!("writing {}", path.display()), e))?;
        return Ok(StopReason::PowerOff);
    }

    if let Some(listener) = hvc_listener {
        let machine = machine.clone();
        std::thread::spawn(move || serve_console(listener, hvc_client, machine, 1));
    }
    {
        let machine = machine.clone();
        std::thread::spawn(move || stdin_thread(machine));
    }
    if let Some(balloon) = machine.balloon().cloned() {
        let mut targets = args.balloon_targets.clone();
        targets.sort_by(|a, b| a.1.total_cmp(&b.1));
        let every = args.balloon_stats;
        std::thread::spawn(move || balloon_thread(balloon, targets, every));
    }

    use crate_core::board::CpuBackend;
    let backend: Box<dyn CpuBackend> = match args.backend {
        #[cfg(target_os = "macos")]
        Backend::Hvf => Box::new(crate_hvf::Hvf::new()),
        #[cfg(not(target_os = "macos"))]
        Backend::Hvf => {
            drop(machine);
            return Err(Error::Unsupported("hvf is macOS only".into()));
        }
        Backend::Jit => {
            let mut jit = crate_jit::backend::Jit::new();
            if let Some(mib) = args.code_mib {
                jit = jit.in_region(crate_host::jit::JitRegion::shared(mib << 20)?);
            }
            Box::new(match &args.jit_cache {
                Some(p) => jit.with_translation_cache(p, None),
                None => jit,
            })
        }
    };
    crate_core::info!(
        "{} CPUs, {} MiB, on {}",
        args.cpus,
        args.memory_mib,
        backend.name()
    );
    machine.run(backend.as_ref())
}

/// Sets the balloon's targets on schedule and prints its counters.
fn balloon_thread(
    balloon: crate_virt::BalloonControl,
    targets: Vec<(u64, f64)>,
    every: Option<f64>,
) {
    let start = std::time::Instant::now();
    let mut targets = targets.into_iter().peekable();
    let mut next_stats = every.unwrap_or(f64::INFINITY);
    loop {
        let now = start.elapsed().as_secs_f64();
        while let Some(&(mib, at)) = targets.peek() {
            if at > now {
                break;
            }
            balloon.set_target(mib << 20);
            eprintln!("crate-run: balloon: t={now:.1} target {mib} MiB");
            targets.next();
        }
        if now >= next_stats {
            let s = balloon.stats();
            eprintln!(
                "crate-run: balloon: t={now:.1} active={} reporting={} target={} actual={} reported={} released={} MiB; guest free={} avail={} cache={} MiB",
                s.active,
                s.reporting,
                (s.target_pages as u64) >> 8,
                (s.actual_pages as u64) >> 8,
                s.reported_bytes >> 20,
                s.released_bytes >> 20,
                s.guest.free >> 20,
                s.guest.available >> 20,
                s.guest.caches >> 20
            );
            balloon.request_stats();
            next_stats += every.unwrap_or(f64::INFINITY);
        }
        let wake = targets.peek().map_or(next_stats, |t| t.1.min(next_stats));
        if wake.is_infinite() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_secs_f64(
            (wake - now).clamp(0.01, 1.0),
        ));
    }
}

fn main() {
    let args = match parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return;
        }
        Err(e) => {
            eprintln!("crate-run: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let terminal = RawTerminal::enter();
    // A raw terminal does not turn \n into \r\n.
    let newline = if terminal.is_raw() { "\r\n" } else { "\n" };
    crate_core::log::set_sink(
        Some(Box::new(move |level, message| {
            eprint!("crate-run: {}: {message}{newline}", level.name())
        })),
        args.log,
    );
    let result = run(args);
    drop(terminal);
    let code = match result {
        Ok(StopReason::PowerOff) => 0,
        Ok(StopReason::Reset) => {
            eprintln!("crate-run: the guest asked to restart");
            0
        }
        Ok(StopReason::Killed) => 130,
        Ok(StopReason::Error(e)) => {
            eprintln!("crate-run: stopped: {e}");
            1
        }
        Err(e) => {
            eprintln!("crate-run: {e}");
            1
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_forwards() {
        let f = parse_forward("2223:22").unwrap();
        assert_eq!(
            (f.udp, f.host_addr, f.host_port, f.guest_port),
            (false, Ipv4Addr::LOCALHOST, 2223, 22)
        );
        let f = parse_forward("udp:0.0.0.0:5353:53").unwrap();
        assert_eq!(
            (f.udp, f.host_addr, f.host_port, f.guest_port),
            (true, Ipv4Addr::UNSPECIFIED, 5353, 53)
        );
        assert!(parse_forward("tcp:22").is_err());
        assert!(parse_forward("99999:22").is_err());
    }

    #[test]
    fn parses_arguments() {
        let args = [
            "--kernel",
            "k",
            "--disk",
            "d.img,ro",
            "--disk",
            "e.img",
            "--forward",
            "2223:22",
            "--cpus",
            "4",
        ];
        let a = parse(args.iter().map(|s| s.to_string())).unwrap();
        assert_eq!(
            a.disks,
            vec![("d.img".into(), true), ("e.img".into(), false)]
        );
        assert!(a.net, "a forward implies the network");
        assert_eq!(a.cpus, 4);
        assert!(
            parse(["--cpus", "4"].iter().map(|s| s.to_string())).is_err(),
            "no kernel"
        );
        assert_eq!(
            parse_modes("800x600,1280x960").unwrap(),
            [Mode::new(800, 600), Mode::new(1280, 960)]
        );
        assert!(parse_modes("800x").is_err());
        assert!(parse_modes("5000x600").is_err());
    }
}
