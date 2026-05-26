mod command;
mod device_kind;
mod flowgraph;
mod mock;
#[cfg(target_os = "openbsd")]
pub(crate) mod rtlsdr_source;
mod silence;
mod sink;
#[cfg(target_os = "openbsd")]
mod sndio_sink;
mod tee;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;

use crossbeam_channel::{Receiver, Sender};
#[cfg(not(target_os = "openbsd"))]
use futuresdr::seify::{Device, GenericDevice};

pub use command::DspCommand;
pub use device_kind::DeviceKind;

/// Radio mode codes shared between UI and DSP via `Atoms::radio_mode`.
pub const MODE_OFF: u8 = 0;
pub const MODE_WBFM: u8 = 1;
pub const MODE_NBFM: u8 = 2;
pub const MODE_AM: u8 = 3;

/// Open the requested SDR device. Call this BEFORE `ratatui::init()` so that
/// the noisy SoapySDR / librtlsdr "[INFO] Opening..." prints land on the
/// normal terminal rather than corrupting the TUI buffer.
#[cfg(not(target_os = "openbsd"))]
pub fn open_device(kind: DeviceKind) -> std::result::Result<Device<GenericDevice>, String> {
    silence::silenced(|| Device::from_args(kind.open_args()))
        .map_err(|e| format!("Failed to open {}: {e}", kind.label()))
}

/// On OpenBSD, device opening is deferred to the RtlsdrSource block (which
/// uses synchronous reads). This is a no-op probe that always succeeds for
/// RTL-SDR.
#[cfg(target_os = "openbsd")]
pub fn open_device(_kind: DeviceKind) -> std::result::Result<(), String> {
    Ok(())
}

/// Spawn the DSP/data thread running a FutureSDR flowgraph.
#[cfg(not(target_os = "openbsd"))]
pub fn spawn_dsp_thread(
    dev: Device<GenericDevice>,
    sample_rate: u32,
    initial_freq: u64,
    tx: Sender<Vec<f32>>,
    cmd_rx: Receiver<DspCommand>,
    quit: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        if let Err(e) = flowgraph::run(dev, sample_rate, initial_freq, tx, cmd_rx, quit) {
            let _ = std::fs::write("/tmp/sdrrat_dsp.log", format!("flowgraph error: {e}"));
        }
    })
}

/// OpenBSD: spawn DSP thread using direct librtlsdr sync reads.
#[cfg(target_os = "openbsd")]
pub fn spawn_dsp_thread(
    _dev: (),
    sample_rate: u32,
    initial_freq: u64,
    tx: Sender<Vec<f32>>,
    cmd_rx: Receiver<DspCommand>,
    quit: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        if let Err(e) = flowgraph::run_openbsd(sample_rate, initial_freq, tx, cmd_rx, quit) {
            let _ = std::fs::write("/tmp/sdrrat_dsp.log", format!("flowgraph error: {e}"));
        }
    })
}

/// Spawn the mock DSP thread used by `--test` mode.
pub fn spawn_mock_dsp_thread(
    tx: Sender<Vec<f32>>,
    cmd_rx: Receiver<DspCommand>,
    quit: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    mock::spawn(tx, cmd_rx, quit)
}
