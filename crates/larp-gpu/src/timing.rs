//! High-resolution sub-millisecond waits for frame pacing, frame-generation
//! presentation, and GPU/CPU memory-gate polling.
//!
//! Plain `std::thread::sleep` and `Condvar::wait_timeout` on Windows round up
//! to the OS timer tick (1–2 ms even with `timeBeginPeriod(1)`), which causes
//! visible frame-to-frame jitter and 1–2 ms stalls on 100–500 µs waits.
//! This module pairs a thread-local `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`
//! timer with a brief `SwitchToThread` + `spin_loop` tail so waits land within
//! tens of microseconds of their target without spinning across milliseconds.

use std::time::{Duration, Instant};

#[cfg(windows)]
mod imp {
    use std::cell::Cell;
    use std::ptr;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE,
        SetWaitableTimerEx, SwitchToThread, TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    struct Timer(HANDLE);

    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: handle created by `CreateWaitableTimerExW`.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    thread_local! {
        static HIGH_RES_TIMER: Cell<Option<Timer>> = const { Cell::new(None) };
        static HIGH_RES_UNAVAILABLE: Cell<bool> = const { Cell::new(false) };
    }

    /// Waits for `duration` using the thread-local high-resolution waitable
    /// timer when supported; returns `false` if unavailable so the caller can
    /// fall back to `std::thread::sleep`.
    fn wait_timer(duration: Duration) -> bool {
        if HIGH_RES_UNAVAILABLE.get() {
            return false;
        }
        let handle = HIGH_RES_TIMER.with(|cell| {
            if let Some(t) = cell.take() {
                let h = t.0;
                cell.set(Some(t));
                return Some(h);
            }
            // SAFETY: anonymous high-resolution waitable timer.
            let h = unsafe {
                CreateWaitableTimerExW(
                    ptr::null(),
                    ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if h.is_null() {
                HIGH_RES_UNAVAILABLE.set(true);
                None
            } else {
                cell.set(Some(Timer(h)));
                Some(h)
            }
        });
        let Some(handle) = handle else {
            return false;
        };
        // Negative relative due time in 100-nanosecond intervals.
        let ticks = (duration.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
        let due = -ticks;
        // SAFETY: valid timer handle owned by this thread-local.
        let armed = unsafe {
            SetWaitableTimerEx(handle, &due, 0, None, ptr::null(), ptr::null(), 0)
        };
        if armed == 0 {
            return false;
        }
        // SAFETY: valid timer handle.
        unsafe { WaitForSingleObject(handle, INFINITE) };
        true
    }

    #[inline]
    pub(super) fn yield_thread() {
        // SAFETY: plain scheduler yield.
        unsafe { SwitchToThread() };
    }

    /// Margin left for the yield/spin tail after the kernel timer wakes.
    const TAIL_MARGIN: Duration = Duration::from_micros(350);
    /// Threshold below which we switch from `SwitchToThread` to `spin_loop`.
    const SPIN_THRESHOLD: Duration = Duration::from_micros(80);

    pub(super) fn sleep_until_or(deadline: Instant, mut abort: impl FnMut() -> bool) {
        loop {
            if abort() {
                return;
            }
            let now = Instant::now();
            let Some(rem) = deadline.checked_duration_since(now) else {
                return;
            };
            if rem.is_zero() {
                return;
            }
            if rem > TAIL_MARGIN {
                // Chunk long sleeps when an abort predicate might fire, or arm
                // directly up to `rem - TAIL_MARGIN`.
                let nap = rem - TAIL_MARGIN;
                if !wait_timer(nap) {
                    std::thread::sleep(nap.saturating_sub(Duration::from_micros(500)).max(Duration::from_millis(1)));
                }
            } else if rem > SPIN_THRESHOLD {
                yield_thread();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// Short kernel-assisted sleep of `duration` (e.g. 100 µs) using the
    /// high-resolution waitable timer when available, avoiding Windows' 1–2 ms
    /// `Sleep(1)` floor.
    pub(super) fn sleep_short(duration: Duration) {
        if duration.is_zero() {
            return;
        }
        if !wait_timer(duration) {
            sleep_until_or(Instant::now() + duration, || false);
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::time::{Duration, Instant};

    #[inline]
    pub(super) fn yield_thread() {
        std::thread::yield_now();
    }

    pub(super) fn sleep_until_or(deadline: Instant, mut abort: impl FnMut() -> bool) {
        while !abort() {
            let now = Instant::now();
            let Some(rem) = deadline.checked_duration_since(now) else {
                return;
            };
            if rem > Duration::from_millis(2) {
                std::thread::sleep(rem - Duration::from_millis(1));
            } else if rem > Duration::from_micros(150) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    pub(super) fn sleep_short(duration: Duration) {
        std::thread::sleep(duration);
    }
}

/// Yields the current thread's remainder of its time slice to any ready thread
/// on the same processor (`SwitchToThread` on Windows).
#[allow(dead_code)]
#[inline]
pub(crate) fn yield_thread() {
    imp::yield_thread();
}

/// Sleeps with sub-millisecond accuracy until `deadline` (or until `abort`
/// returns `true`).
pub(crate) fn sleep_until_or(deadline: Instant, abort: impl FnMut() -> bool) {
    imp::sleep_until_or(deadline, abort);
}

/// Sleeps with sub-millisecond accuracy until `deadline`.
pub(crate) fn sleep_until(deadline: Instant) {
    imp::sleep_until_or(deadline, || false);
}

/// Sleeps with sub-millisecond accuracy for `duration`.
pub(crate) fn sleep_for(duration: Duration) {
    if duration.is_zero() {
        return;
    }
    sleep_until(Instant::now() + duration);
}

/// Sleeps for a short polling interval (e.g. 100 µs) using a high-resolution
/// waitable timer without burning CPU in a spin tail.
pub(crate) fn sleep_short(duration: Duration) {
    imp::sleep_short(duration);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn sleep_for_zero_returns_immediately() {
        let start = Instant::now();
        sleep_for(Duration::ZERO);
        assert!(start.elapsed() < Duration::from_millis(10));
    }

    #[test]
    fn sleep_until_or_honors_abort() {
        let stop = AtomicBool::new(true);
        let start = Instant::now();
        sleep_until_or(start + Duration::from_secs(5), || stop.load(Ordering::Relaxed));
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn sleep_for_sub_ms_is_bounded() {
        let start = Instant::now();
        sleep_for(Duration::from_micros(400));
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_micros(350));
        assert!(elapsed < Duration::from_millis(50));
    }
}
