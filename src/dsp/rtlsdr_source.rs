//! RTL-SDR source block using synchronous reads via librtlsdr.
//!
//! OpenBSD's libusb doesn't support async bulk transfers, which breaks
//! SoapyRTLSDR's streaming. This block calls `rtlsdr_read_sync` on a
//! dedicated thread and feeds Complex32 samples into the FutureSDR
//! flowgraph.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread;

use futuresdr::num_complex::Complex32;
use futuresdr::runtime::dev::prelude::*;

// ── librtlsdr FFI ────────────────────────────────────────────────────────

#[repr(C)]
struct RtlsdrDev {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn rtlsdr_open(dev: *mut *mut RtlsdrDev, index: u32) -> libc::c_int;
    fn rtlsdr_close(dev: *mut RtlsdrDev) -> libc::c_int;
    fn rtlsdr_set_sample_rate(dev: *mut RtlsdrDev, rate: u32) -> libc::c_int;
    fn rtlsdr_set_center_freq(dev: *mut RtlsdrDev, freq: u32) -> libc::c_int;
    fn rtlsdr_set_tuner_gain_mode(dev: *mut RtlsdrDev, manual: libc::c_int) -> libc::c_int;
    fn rtlsdr_set_tuner_gain(dev: *mut RtlsdrDev, gain: libc::c_int) -> libc::c_int;
    fn rtlsdr_set_agc_mode(dev: *mut RtlsdrDev, on: libc::c_int) -> libc::c_int;
    fn rtlsdr_reset_buffer(dev: *mut RtlsdrDev) -> libc::c_int;
    fn rtlsdr_read_sync(
        dev: *mut RtlsdrDev,
        buf: *mut c_void,
        len: libc::c_int,
        n_read: *mut libc::c_int,
    ) -> libc::c_int;
}

struct DevPtr(*mut RtlsdrDev);
unsafe impl Send for DevPtr {}

impl DevPtr {
    fn as_ptr(&self) -> *mut RtlsdrDev { self.0 }
}

// ── Source block ──────────────────────────────────────────────────────────

/// Shared atomics for tuning the device from the command pump without
/// rebuilding the flowgraph.
pub struct RtlsdrAtoms {
    pub freq: Arc<AtomicU64>,
    pub gain_tenths: Arc<AtomicU32>,
}

impl RtlsdrAtoms {
    pub fn new(freq: u64, gain_tenths: u32) -> Self {
        Self {
            freq: Arc::new(AtomicU64::new(freq)),
            gain_tenths: Arc::new(AtomicU32::new(gain_tenths)),
        }
    }
}

const READ_BUF_LEN: usize = 64 * 1024; // 64 KiB per read (must be multiple of 512)
const QUEUE_SIZE: usize = 4;

#[derive(Block)]
pub struct RtlsdrSource<O: CpuBufferWriter<Item = Complex32> = DefaultCpuWriter<Complex32>> {
    #[output]
    output: O,
    sample_rate: u32,
    initial_freq: u64,
    gain_tenths: u32,
    rx: Option<mpsc::Receiver<Vec<Complex32>>>,
    reader_thread: Option<thread::JoinHandle<()>>,
    quit: Arc<AtomicBool>,
    atoms: Option<RtlsdrAtoms>,
    leftover: Vec<Complex32>,
    leftover_pos: usize,
}

unsafe impl<O: CpuBufferWriter<Item = Complex32>> Send for RtlsdrSource<O> {}

impl RtlsdrSource<DefaultCpuWriter<Complex32>> {
    pub fn new(
        sample_rate: u32,
        initial_freq: u64,
        gain_tenths: u32,
        atoms: RtlsdrAtoms,
    ) -> Self {
        RtlsdrSource {
            output: DefaultCpuWriter::default(),
            sample_rate,
            initial_freq,
            gain_tenths,
            rx: None,
            reader_thread: None,
            quit: Arc::new(AtomicBool::new(false)),
            atoms: Some(atoms),
            leftover: Vec::new(),
            leftover_pos: 0,
        }
    }
}

/// Convert interleaved u8 I/Q pairs to Complex32. RTL-SDR outputs unsigned
/// 8-bit samples centered at 127.5.
fn u8_iq_to_complex(raw: &[u8]) -> Vec<Complex32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let re = (raw[2 * i] as f32 - 127.5) / 127.5;
        let im = (raw[2 * i + 1] as f32 - 127.5) / 127.5;
        out.push(Complex32::new(re, im));
    }
    out
}

#[doc(hidden)]
impl<O> Kernel for RtlsdrSource<O>
where
    O: CpuBufferWriter<Item = Complex32>,
{
    async fn init(&mut self, _mo: &mut MessageOutputs, _b: &mut BlockMeta) -> Result<()> {
        // Silence librtlsdr's noisy stderr prints during device setup.
        let _silence = super::silence::SilencedStderr::new();

        let mut dev_ptr: *mut RtlsdrDev = std::ptr::null_mut();
        let ret = unsafe { rtlsdr_open(&mut dev_ptr, 0) };
        if ret != 0 || dev_ptr.is_null() {
            return Err(Error::InvalidParameter.into());
        }

        unsafe {
            rtlsdr_set_sample_rate(dev_ptr, self.sample_rate);
            rtlsdr_set_center_freq(dev_ptr, self.initial_freq as u32);
            if self.gain_tenths == 0 {
                rtlsdr_set_agc_mode(dev_ptr, 1);
                rtlsdr_set_tuner_gain_mode(dev_ptr, 0);
            } else {
                rtlsdr_set_agc_mode(dev_ptr, 0);
                rtlsdr_set_tuner_gain_mode(dev_ptr, 1);
                rtlsdr_set_tuner_gain(dev_ptr, self.gain_tenths as libc::c_int);
            }
            rtlsdr_reset_buffer(dev_ptr);
        }

        let (tx, rx) = mpsc::channel::<Vec<Complex32>>(QUEUE_SIZE);
        self.rx = Some(rx);

        let dev = DevPtr(dev_ptr);
        let quit = Arc::clone(&self.quit);
        let atoms = self.atoms.take().unwrap();

        self.reader_thread = Some(thread::spawn(move || {
            let mut buf = vec![0u8; READ_BUF_LEN];
            let mut last_freq = atoms.freq.load(Ordering::Relaxed);
            let mut last_gain = atoms.gain_tenths.load(Ordering::Relaxed);

            while !quit.load(Ordering::Relaxed) {
                // Check for frequency/gain changes
                let cur_freq = atoms.freq.load(Ordering::Relaxed);
                if cur_freq != last_freq {
                    let _s = super::silence::SilencedStderr::new();
                    unsafe { rtlsdr_set_center_freq(dev.as_ptr(), cur_freq as u32) };
                    last_freq = cur_freq;
                }
                let cur_gain = atoms.gain_tenths.load(Ordering::Relaxed);
                if cur_gain != last_gain {
                    let _s = super::silence::SilencedStderr::new();
                    if cur_gain == 0 {
                        unsafe {
                            rtlsdr_set_agc_mode(dev.as_ptr(), 1);
                            rtlsdr_set_tuner_gain_mode(dev.as_ptr(), 0);
                        }
                    } else {
                        unsafe {
                            rtlsdr_set_agc_mode(dev.as_ptr(), 0);
                            rtlsdr_set_tuner_gain_mode(dev.as_ptr(), 1);
                            rtlsdr_set_tuner_gain(dev.as_ptr(), cur_gain as libc::c_int);
                        }
                    }
                    last_gain = cur_gain;
                }

                let mut n_read: libc::c_int = 0;
                let ret = unsafe {
                    rtlsdr_read_sync(
                        dev.as_ptr(),
                        buf.as_mut_ptr() as *mut c_void,
                        buf.len() as libc::c_int,
                        &mut n_read,
                    )
                };
                if ret != 0 || n_read <= 0 {
                    continue;
                }

                let samples = u8_iq_to_complex(&buf[..n_read as usize]);
                let send_result = futuresdr::futures::executor::block_on(tx.send(samples));
                if send_result.is_err() {
                    break; // receiver dropped
                }
            }

            let _s = super::silence::SilencedStderr::new();
            unsafe { rtlsdr_close(dev.as_ptr()) };
        }));

        Ok(())
    }

    async fn deinit(&mut self, _mo: &mut MessageOutputs, _b: &mut BlockMeta) -> Result<()> {
        self.quit.store(true, Ordering::Relaxed);
        self.rx = None; // drop receiver to unblock sender
        if let Some(t) = self.reader_thread.take() {
            let _ = t.join();
        }
        Ok(())
    }

    async fn work(
        &mut self,
        io: &mut WorkIo,
        _mo: &mut MessageOutputs,
        _meta: &mut BlockMeta,
    ) -> Result<()> {
        let out = self.output.slice();
        let out_len = out.len();
        if out_len == 0 {
            return Ok(());
        }

        let mut written = 0;

        // Drain leftover from previous iteration
        if self.leftover_pos < self.leftover.len() {
            let remaining = &self.leftover[self.leftover_pos..];
            let n = remaining.len().min(out_len);
            out[..n].copy_from_slice(&remaining[..n]);
            self.leftover_pos += n;
            written += n;
            if self.leftover_pos >= self.leftover.len() {
                self.leftover.clear();
                self.leftover_pos = 0;
            }
        }

        // Try to get more data if we have space
        while written < out_len {
            if let Some(rx) = &self.rx {
                match rx.recv().await {
                    Some(samples) => {
                        let n = samples.len().min(out_len - written);
                        out[written..written + n].copy_from_slice(&samples[..n]);
                        written += n;
                        if n < samples.len() {
                            self.leftover = samples;
                            self.leftover_pos = n;
                        }
                    }
                    None => {
                        io.finished = true;
                        break;
                    }
                }
            } else {
                io.finished = true;
                break;
            }
            break; // Don't loop waiting — produce what we have
        }

        self.output.produce(written);

        Ok(())
    }
}
