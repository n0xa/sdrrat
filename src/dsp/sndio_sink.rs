//! Audio sink using OpenBSD's native sndio API.
//!
//! Replaces cpal's `AudioSink` which has no OpenBSD backend. Uses raw FFI
//! to libsndio, converting f32 samples to s16le for playback.
//!
//! Blocking `sio_write()` calls run on a dedicated thread so the FutureSDR
//! async executor is never stalled.

use std::ffi::c_void;
use std::ptr;
use std::thread;

use futuresdr::runtime::dev::prelude::*;

// ── sndio FFI ────────────────────────────────────────────────────────────

const SIO_PLAY: libc::c_uint = 1;

#[repr(C)]
struct SioHdl {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone)]
struct SioPar {
    bits: libc::c_uint,
    bps: libc::c_uint,
    sig: libc::c_uint,
    le: libc::c_uint,
    msb: libc::c_uint,
    rchan: libc::c_uint,
    pchan: libc::c_uint,
    rate: libc::c_uint,
    bufsz: libc::c_uint,
    xrun: libc::c_uint,
    round: libc::c_uint,
    appbufsz: libc::c_uint,
    __pad: [libc::c_int; 3],
    __magic: libc::c_uint,
}

unsafe extern "C" {
    fn sio_open(name: *const libc::c_char, mode: libc::c_uint, nbio: libc::c_int) -> *mut SioHdl;
    fn sio_close(hdl: *mut SioHdl);
    fn sio_initpar(par: *mut SioPar);
    fn sio_setpar(hdl: *mut SioHdl, par: *mut SioPar) -> libc::c_int;
    fn sio_start(hdl: *mut SioHdl) -> libc::c_int;
    fn sio_stop(hdl: *mut SioHdl) -> libc::c_int;
    fn sio_write(hdl: *mut SioHdl, buf: *const c_void, nbytes: libc::size_t) -> libc::size_t;
}

// ── FutureSDR block ──────────────────────────────────────────────────────

/// Wrapper so we can send the raw pointer across threads.
struct HdlPtr(*mut SioHdl);
unsafe impl Send for HdlPtr {}

impl HdlPtr {
    fn as_ptr(&self) -> *mut SioHdl { self.0 }
}

const QUEUE_SIZE: usize = 5;

#[derive(Block)]
pub struct SndioSink<I: CpuBufferReader<Item = f32> = DefaultCpuReader<f32>> {
    #[input]
    input: I,
    sample_rate: u32,
    channels: u16,
    min_buffer_size: usize,
    buf: Vec<f32>,
    tx: Option<mpsc::Sender<Vec<i16>>>,
    writer_thread: Option<thread::JoinHandle<()>>,
}

impl SndioSink<DefaultCpuReader<f32>> {
    pub fn new(sample_rate: u32, channels: u16) -> Result<Self> {
        Ok(SndioSink {
            input: DefaultCpuReader::default(),
            sample_rate,
            channels,
            min_buffer_size: 2048,
            buf: Vec::new(),
            tx: None,
            writer_thread: None,
        })
    }
}

// The struct holds a JoinHandle which isn't Send by default due to SioHdl
unsafe impl<I: CpuBufferReader<Item = f32>> Send for SndioSink<I> {}

#[doc(hidden)]
impl<I> Kernel for SndioSink<I>
where
    I: CpuBufferReader<Item = f32>,
{
    async fn init(&mut self, _mo: &mut MessageOutputs, _b: &mut BlockMeta) -> Result<()> {
        let hdl = unsafe { sio_open(ptr::null(), SIO_PLAY, 0) };
        if hdl.is_null() {
            return Err(Error::InvalidParameter.into());
        }

        let mut par: SioPar = unsafe { std::mem::zeroed() };
        unsafe { sio_initpar(&mut par) };
        par.bits = 16;
        par.bps = 2;
        par.sig = 1;
        par.le = 1;
        par.pchan = self.channels as libc::c_uint;
        par.rate = self.sample_rate as libc::c_uint;
        par.appbufsz = self.sample_rate as libc::c_uint / 10;

        if unsafe { sio_setpar(hdl, &mut par) } == 0 {
            unsafe { sio_close(hdl) };
            return Err(Error::InvalidParameter.into());
        }
        if unsafe { sio_start(hdl) } == 0 {
            unsafe { sio_close(hdl) };
            return Err(Error::InvalidParameter.into());
        }

        let (tx, rx) = mpsc::channel::<Vec<i16>>(QUEUE_SIZE);
        self.tx = Some(tx);

        let hdl_ptr = HdlPtr(hdl);
        self.writer_thread = Some(thread::spawn(move || {
            futuresdr::futures::executor::block_on(async {
                loop {
                    let Some(samples) = rx.recv().await else { break };
                    if samples.is_empty() {
                        break;
                    }
                    let ptr = samples.as_ptr() as *const c_void;
                    let bytes = samples.len() * 2;
                    let mut written = 0;
                    while written < bytes {
                        let w = unsafe {
                            sio_write(hdl_ptr.as_ptr(), ptr.add(written), bytes - written)
                        };
                        if w == 0 {
                            return;
                        }
                        written += w;
                    }
                }
            });
            unsafe {
                sio_stop(hdl_ptr.as_ptr());
                sio_close(hdl_ptr.as_ptr());
            }
        }));

        Ok(())
    }

    async fn deinit(&mut self, _mo: &mut MessageOutputs, _b: &mut BlockMeta) -> Result<()> {
        // Send empty vec to signal shutdown
        if let Some(tx) = self.tx.as_mut() {
            let _ = tx.send(Vec::new()).await;
        }
        self.tx = None;
        if let Some(t) = self.writer_thread.take() {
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
        let samples = self.input.slice();
        let n = samples.len();

        self.buf.extend_from_slice(samples);
        if self.buf.len() >= self.min_buffer_size || self.input.finished() {
            // Convert f32 [-1.0, 1.0] → i16 and send to writer thread
            let s16: Vec<i16> = self.buf.drain(..).map(|s| {
                (s.clamp(-1.0, 1.0) * 32767.0) as i16
            }).collect();
            self.tx.as_mut().unwrap().send(s16).await?;
        }

        self.input.consume(n);

        if self.input.finished() {
            io.finished = true;
        }

        Ok(())
    }
}
