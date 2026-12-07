//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache
//! (e.g. AMD X3D dual-CCD), or cores of a faster class (Intel P/E).
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default:
//!   - Title threads and latency-critical GPU sync/pacer threads are bound to
//!     the host's better cores ([`better`], e.g. the 3D V-Cache CCD on dual-CCD
//!     X3D CPUs) and spread across physical cores first via
//!     `SetThreadIdealProcessorEx` so hot threads avoid colliding on SMT
//!     siblings while still letting the OS load-balance within those cores.
//!   - Offload and background threads (DirectStorage decompression, pipeline
//!     compiles, shadow buffer copies, command-list recycling, texture staging,
//!     writers, COM reaper) are isolated to the host's secondary cores
//!     (`allowed & !better`, e.g. CCD1 on dual-CCD X3D or E-cores on Intel
//!     hybrid) unless `LARP_OFFLOAD=0`, so they utilize the rest of the CPU
//!     without preempting title threads or polluting the 3D V-Cache.
//!   - Latency-critical sync threads (`larp-relay`, `larp-late-wait`,
//!     `larp-value-wait`, `larp-frame-pacer`) run at `ABOVE_NORMAL` priority.
//! - `soft`: title threads prefer the better cores via
//!   `SetThreadIdealProcessorEx` without a hard affinity wall (allowing
//!   overflow onto secondary cores under extreme saturation), while offload
//!   and background threads still run on secondary cores.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated one host core per console processor.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// `PROCESSOR_NUMBER` for `SetThreadIdealProcessorEx`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// Orders the logical processors in `mask` physical-core-first: first one
/// hardware thread from every physical core (e.g. `0, 2, 4, ..., 14`), then
/// the second SMT sibling of each core (`1, 3, 5, ..., 15`). Spreading thread
/// ideal processors in this order avoids packing two hot threads onto the same
/// physical core while other physical cores are idle.
fn physical_first(mask: u64, cores: &[(u8, u64)]) -> Vec<u8> {
    if mask == 0 {
        return Vec::new();
    }
    let mut per_core: Vec<Vec<u8>> = cores
        .iter()
        .filter_map(|&(_, core_mask)| {
            let m = core_mask & mask;
            if m == 0 {
                return None;
            }
            let mut bits = Vec::new();
            let mut rem = m;
            while rem != 0 {
                let bit = rem.trailing_zeros() as u8;
                bits.push(bit);
                rem &= rem - 1;
            }
            Some(bits)
        })
        .collect();
    per_core.sort_unstable_by_key(|bits| bits[0]);
    let mut order = Vec::with_capacity(mask.count_ones() as usize);
    let max_smt = per_core.iter().map(Vec::len).max().unwrap_or(0);
    for smt in 0..max_smt {
        for bits in &per_core {
            if let Some(&cpu) = bits.get(smt) {
                order.push(cpu);
            }
        }
    }
    if order.is_empty() {
        let mut rem = mask;
        while rem != 0 {
            order.push(rem.trailing_zeros() as u8);
            rem &= rem - 1;
        }
    }
    order
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where the
/// sizes of those caches differ (a processor with the stacked cache on one
/// half of its cores), else all of that class. `None` where the host does
/// not describe its cores or has several processor groups.
fn better(cores: &[(u8, u64)]) -> Option<u64> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let largest = caches.iter().map(|cache| cache.0).max();
    let under = caches.iter().filter(|cache| Some(cache.0) == largest).fold(0, |all, cache| all | cache.1);
    Some(if under & fast != 0 { under & fast } else { fast })
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fast,
    Soft,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_CORES").as_deref().map(str::trim) {
            Ok("title") => Mode::Title,
            Ok("free") => Mode::Free,
            Ok("soft") => Mode::Soft,
            Ok("fast") | Err(_) => Mode::Fast,
            Ok(other) => {
                tracing::warn!("thread placement: LARP_CORES={other} is none of fast, soft, title and free; fast is used");
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Whether secondary-core offload isolation is enabled (`LARP_OFFLOAD`, on by
/// default; set `0` or `off` to let background/offload threads share all cores).
fn offload_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_OFFLOAD")
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
    })
}

/// Computed placement plan for this host and mode.
struct Plan {
    /// Hard affinity mask for title + sync threads (`None` in `Soft`/`Free`/`Title` or uniform CPUs).
    fast_bound: Option<usize>,
    /// Hard affinity mask for offload + background threads (`Some(other)` on dual-CCD/hybrid CPUs
    /// when `LARP_OFFLOAD` is on and mode is `Fast` or `Soft`).
    offload_bound: Option<usize>,
    /// Physical-core-first logical processor sequence for title/sync threads.
    fast_order: Vec<u8>,
    /// Physical-core-first logical processor sequence for offload/background threads.
    offload_order: Vec<u8>,
}

fn plan() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(compute_plan)
}

fn compute_plan() -> Plan {
    let m = mode();
    if matches!(m, Mode::Free | Mode::Title) {
        return Plan {
            fast_bound: None,
            offload_bound: None,
            fast_order: Vec::new(),
            offload_order: Vec::new(),
        };
    }
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return Plan {
            fast_bound: None,
            offload_bound: None,
            fast_order: Vec::new(),
            offload_order: Vec::new(),
        };
    }
    let Ok(cores) = classed_cores() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return Plan {
            fast_bound: None,
            offload_bound: None,
            fast_order: Vec::new(),
            offload_order: Vec::new(),
        };
    };
    let all_order = physical_first(allowed as u64, &cores);
    let Some(better_mask) = better(&cores) else {
        return Plan {
            fast_bound: None,
            offload_bound: None,
            fast_order: all_order,
            offload_order: Vec::new(),
        };
    };
    let wanted = better_mask & allowed as u64;
    let other = (allowed as u64) & !wanted;
    if wanted == 0 || other == 0 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike; spreading threads across physical cores first"
        );
        return Plan {
            fast_bound: None,
            offload_bound: None,
            fast_order: all_order,
            offload_order: Vec::new(),
        };
    }
    let fast_bound = (m == Mode::Fast).then_some(wanted as usize);
    let offload_bound = offload_enabled().then_some(other as usize);
    let fast_order = physical_first(wanted, &cores);
    let offload_order = if offload_bound.is_some() {
        physical_first(other, &cores)
    } else {
        all_order
    };
    match (m, offload_bound) {
        (Mode::Fast, Some(_)) => tracing::info!(
            fast = listed(wanted),
            offload = listed(other),
            "thread placement: two-tier partitioning active — title & per-frame GPU threads on fast/V-Cache cores; \
             async streaming & background workers (DirectStorage, XMA audio, pipeline compiles, writers, COM reaper) \
             isolated to secondary cores"
        ),
        (Mode::Fast, None) => tracing::info!(
            bound = listed(wanted),
            free = listed(allowed as u64),
            "thread placement: title & sync threads bound to fast cores (LARP_OFFLOAD=0; other threads run on all processors)"
        ),
        (Mode::Soft, Some(_)) => tracing::info!(
            preferred = listed(wanted),
            offload = listed(other),
            "thread placement: LARP_CORES=soft — title threads prefer fast cores via ideal processor with overflow allowed; \
             offload & background workers isolated to secondary cores"
        ),
        (Mode::Soft, None) => tracing::info!(
            preferred = listed(wanted),
            free = listed(allowed as u64),
            "thread placement: LARP_CORES=soft — title threads prefer fast cores via ideal processor"
        ),
        _ => {}
    }
    Plan {
        fast_bound,
        offload_bound,
        fast_order,
        offload_order,
    }
}

/// Reads the mode and topology, and registers placement hooks with `larp-gpu`.
/// Called once, before any title code runs.
pub fn start() {
    let p = plan();
    let offload_count = p.offload_bound.map_or(0, |m| m.count_ones() as usize);
    larp_gpu::set_offload_threads(offload_count);
    larp_gpu::on_frame_thread(frame_thread);
    larp_gpu::on_sync_thread(sync_thread);
    larp_gpu::on_offload_thread(offload_thread);
    larp_gpu::on_background_thread(background_thread);
    #[cfg(feature = "diagnostics")]
    if p.fast_bound.is_some() || p.offload_bound.is_some() {
        larp_gpu::on_report(report);
    }
}

/// Number of dedicated secondary/offload logical processors (0 on uniform CPUs
/// or when `LARP_OFFLOAD=0` / `LARP_CORES=free|title`).
pub fn offload_threads() -> usize {
    plan().offload_bound.map_or(0, |m| m.count_ones() as usize)
}

/// The processors the title's threads are hard-bound to in `Mode::Fast`.
fn bound_to() -> Option<usize> {
    plan().fast_bound
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title = 0,
    Layer = 1,
    Offload = 2,
    Background = 3,
}

/// Threads placed so far: title, layer fast/sync, offload, background; and binds refused.
static BOUND_THREADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static NEXT_FAST_IDEAL: AtomicUsize = AtomicUsize::new(0);
static NEXT_OFFLOAD_IDEAL: AtomicUsize = AtomicUsize::new(0);

/// Whether to assign round-robin physical-core-first ideal processors via
/// `SetThreadIdealProcessorEx` (`LARP_IDEAL_SPREAD=1`, off by default so
/// Windows CPPC2 preferred-core boost scheduling operates unimpeded).
fn ideal_spread_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_IDEAL_SPREAD")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
    })
}

/// Sets a thread's ideal processor hint (`SetThreadIdealProcessorEx`) from
/// `order` in physical-core-first round-robin sequence when enabled.
fn set_ideal(thread: *mut c_void, order: &[u8], counter: &AtomicUsize, force: bool) {
    if (!force && !ideal_spread_enabled()) || order.is_empty() {
        return;
    }
    let idx = counter.fetch_add(1, Relaxed) % order.len();
    let ideal = ProcessorNumber {
        group: 0,
        number: order[idx],
        reserved: 0,
    };
    let set_ideal_fn = host!("kernel32.dll", "SetThreadIdealProcessorEx": extern "system" fn(*mut c_void, *const ProcessorNumber, *mut ProcessorNumber) -> i32);
    let _ = set_ideal_fn(thread, &ideal, std::ptr::null_mut());
}

/// Binds `thread` to `mask` (if `Some`) and optionally assigns an SMT-spread ideal core.
fn apply_affinity(thread: *mut c_void, mask: Option<usize>, order: &[u8], counter: &AtomicUsize, side: Side, force_ideal: bool) {
    if let Some(mask) = mask {
        let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
        if set(thread, mask) == 0 {
            if BOUND_THREADS[4].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
                );
            }
            return;
        }
    }
    set_ideal(thread, order, counter, force_ideal);
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn set_priority(thread: *mut c_void, priority: i32) {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let _ = set(thread, priority);
}

const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Places the calling title thread on the fast cores (CPPC-friendly).
pub fn title_thread() {
    let p = plan();
    let force_ideal = mode() == Mode::Soft;
    apply_affinity(current_thread(), p.fast_bound, &p.fast_order, &NEXT_FAST_IDEAL, Side::Title, force_ideal);
}

/// Places a per-frame hot thread of the layer on the fast cores.
fn frame_thread() {
    let p = plan();
    let force_ideal = mode() == Mode::Soft;
    apply_affinity(current_thread(), p.fast_bound, &p.fast_order, &NEXT_FAST_IDEAL, Side::Layer, force_ideal);
}

/// Places a latency-critical GPU sync/pacer thread on the fast cores and
/// raises its priority to `ABOVE_NORMAL` so fence landings and frame presents
/// never queue behind worker threads.
fn sync_thread() {
    let p = plan();
    let t = current_thread();
    let force_ideal = mode() == Mode::Soft;
    apply_affinity(t, p.fast_bound, &p.fast_order, &NEXT_FAST_IDEAL, Side::Layer, force_ideal);
    set_priority(t, THREAD_PRIORITY_ABOVE_NORMAL);
}

/// Places an async offload worker (DirectStorage, XMA audio) on dedicated
/// secondary cores when available so burst streaming decompression never
/// preempts title threads or pollutes fast-core 3D V-Cache.
pub fn offload_thread() {
    let p = plan();
    let t = current_thread();
    apply_affinity(t, p.offload_bound, &p.offload_order, &NEXT_OFFLOAD_IDEAL, Side::Offload, false);
}

/// Places a low-priority background thread (pipeline compiles, disk writers,
/// COM reaper) on the secondary cores at `BELOW_NORMAL` priority.
pub fn background_thread() {
    let p = plan();
    let t = current_thread();
    apply_affinity(t, p.offload_bound, &p.offload_order, &NEXT_OFFLOAD_IDEAL, Side::Background, false);
    set_priority(t, THREAD_PRIORITY_BELOW_NORMAL);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let now: [u64; 5] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: placed so far: {} title, {} sync/frame, {} offload, {} background; {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3],
        now[4]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, placed where the title's threads run before it
/// starts: created suspended, bound + SMT-spread, then resumed unless the
/// title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    let p = plan();
    let force_ideal = mode() == Mode::Soft;
    if p.fast_bound.is_none() && !force_ideal && !ideal_spread_enabled() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    apply_affinity(thread, p.fast_bound, &p.fast_order, &NEXT_FAST_IDEAL, Side::Title, force_ideal);
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// answer is the mask the thread is taken to have, the better cores); in the
/// other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask), hle_export!(CreateThread)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_first_spreads_smt_siblings() {
        // 8 physical cores with 2 SMT siblings each: (0,1), (2,3), ..., (14,15)
        let cores: Vec<(u8, u64)> = (0..8).map(|c| (0, 0b11u64 << (c * 2))).collect();
        let order = physical_first(0xFFFF, &cores);
        assert_eq!(order, vec![0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]);
    }
}
