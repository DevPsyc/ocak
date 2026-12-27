//! Low-latency persistent spin-then-park worker pool for tight GEMV/GEMM/attention barriers.
//!
//! During active token generation, CPU layers dispatch 4–5 parallel barriers per layer (~100–250 µs
//! each) separated by 10–50 µs of serial norms/RoPE. Rayon's work-stealing deque and `sched_yield`
//! backoff spent ~7% of total CPU time on synchronization/stealing. This pool wakes workers via a
//! single cache-line `Release` store (~50 ns, zero syscalls) during active bursts and parks them on
//! a `Condvar` after ~0.5 ms of inactivity (0% idle CPU).
//!
//! Nested or concurrent callers (or `OCAK_CPU_SPIN=0`) transparently fall back to Rayon so there is
//! never a deadlock or oversubscription.

use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

#[repr(align(64))]
struct PaddedAtomicBool(AtomicBool);

#[derive(Copy, Clone)]
struct JobDesc {
    func: fn(*const (), usize),
    data: *const (),
    n_jobs: usize,
}

// SAFETY: Only written while `busy` is held and before `gen` is bumped with Release;
// read by workers only after observing the new `gen` with Acquire, and cleared before `busy` drops.
unsafe impl Sync for JobDesc {}

struct SpinPool {
    n_threads: usize,
    active_workers: AtomicUsize,
    busy: PaddedAtomicBool,
    gen: PaddedAtomicU64,
    next_job: PaddedAtomicUsize,
    done: PaddedAtomicUsize,
    sleeping: PaddedAtomicUsize,
    job: UnsafeCell<JobDesc>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

// SAFETY: Synchronized via `busy` + `gen` (Acquire/Release) + `done` (Acquire/Release).
unsafe impl Sync for SpinPool {}

fn noop(_: *const (), _: usize) {}

/// Spin cycles before parking on the condvar (~0.5–1 ms on modern x86_64/ARM).
const SPIN_ITERS: u32 = 65_536;

impl SpinPool {
    fn new(n_threads: usize) -> &'static Self {
        let pool = Box::leak(Box::new(Self {
            n_threads,
            active_workers: AtomicUsize::new(0),
            busy: PaddedAtomicBool(AtomicBool::new(false)),
            gen: PaddedAtomicU64(AtomicU64::new(0)),
            next_job: PaddedAtomicUsize(AtomicUsize::new(0)),
            done: PaddedAtomicUsize(AtomicUsize::new(0)),
            sleeping: PaddedAtomicUsize(AtomicUsize::new(0)),
            job: UnsafeCell::new(JobDesc {
                func: noop,
                data: std::ptr::null(),
                n_jobs: 0,
            }),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        }));
        let mut spawned = 0usize;
        for wid in 1..n_threads {
            let p: &'static Self = pool;
            if std::thread::Builder::new()
                .name(format!("ocak-cpu-{wid}"))
                .spawn(move || p.worker_loop())
                .is_ok()
            {
                spawned += 1;
            }
        }
        // SAFETY: Only mutated during one-time init before returning `&'static Self`.
        let actual = spawned + 1;
        pool.active_workers.store(spawned, Ordering::Release);
        let _ = actual;
        pool
    }

    fn worker_loop(&self) {
        let mut last_gen = 0u64;
        loop {
            let mut cur = self.gen.0.load(Ordering::Acquire);
            if cur == last_gen {
                let mut spins = 0u32;
                while cur == last_gen && spins < SPIN_ITERS {
                    std::hint::spin_loop();
                    cur = self.gen.0.load(Ordering::Acquire);
                    spins += 1;
                }
                if cur == last_gen {
                    self.sleeping.0.fetch_add(1, Ordering::SeqCst);
                    let mut guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        cur = self.gen.0.load(Ordering::SeqCst);
                        if cur != last_gen {
                            break;
                        }
                        guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    drop(guard);
                    self.sleeping.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            last_gen = cur;
            // SAFETY: `gen` Acquire pairs with caller's Release after writing `self.job`.
            let desc = unsafe { *self.job.get() };
            let _ = catch_unwind(AssertUnwindSafe(|| loop {
                let j = self.next_job.0.fetch_add(1, Ordering::Relaxed);
                if j >= desc.n_jobs {
                    break;
                }
                (desc.func)(desc.data, j);
            }));
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
}

fn spin_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("OCAK_CPU_SPIN").map(|v| v != "0").unwrap_or(true))
}

fn global_pool() -> &'static SpinPool {
    static POOL: OnceLock<&'static SpinPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = rayon::current_num_threads().max(1);
        SpinPool::new(n)
    })
}

/// True when the global spin pool is currently executing a parallel dispatch (used to avoid nested parallelism).
#[inline]
pub fn is_busy() -> bool {
    spin_enabled() && global_pool().busy.0.load(Ordering::Relaxed)
}

/// Number of worker threads in the CPU pool (matches Rayon's thread count).
#[inline]
pub fn num_threads() -> usize {
    if spin_enabled() {
        global_pool().n_threads
    } else {
        rayon::current_num_threads().max(1)
    }
}

struct BusyGuard<'a>(&'a SpinPool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.busy.0.store(false, Ordering::Release);
    }
}

/// Execute `f(0..n_jobs)` in parallel across the persistent spin pool when called from an outer
/// thread, falling back to Rayon for nested/concurrent callers or `OCAK_CPU_SPIN=0`.
#[inline]
pub fn parallel_for<F: Fn(usize) + Sync + Send>(n_jobs: usize, f: F) {
    if n_jobs == 0 {
        return;
    }
    if n_jobs == 1 {
        f(0);
        return;
    }
    if !spin_enabled() || rayon::current_thread_index().is_some() {
        (0..n_jobs).into_par_iter().for_each(f);
        return;
    }
    let pool = global_pool();
    if pool.n_threads <= 1 {
        for j in 0..n_jobs {
            f(j);
        }
        return;
    }
    if pool
        .busy
        .0
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        (0..n_jobs).into_par_iter().for_each(f);
        return;
    }
    let _guard = BusyGuard(pool);

    fn trampoline<F: Fn(usize) + Sync>(data: *const (), idx: usize) {
        // SAFETY: `data` points to `f` on the caller's stack, valid until all workers signal `done`.
        let f = unsafe { &*(data as *const F) };
        f(idx);
    }

    let n_workers = pool.active_workers.load(Ordering::Acquire);
    if n_workers == 0 {
        for j in 0..n_jobs {
            f(j);
        }
        return;
    }
    // SAFETY: Exclusively owned while `busy == true` and before `gen` increments.
    unsafe {
        *pool.job.get() = JobDesc {
            func: trampoline::<F>,
            data: (&f as *const F) as *const (),
            n_jobs,
        };
    }
    pool.next_job.0.store(0, Ordering::Relaxed);
    pool.done.0.store(0, Ordering::Relaxed);
    let next_gen = pool.gen.0.load(Ordering::Relaxed).wrapping_add(1);
    pool.gen.0.store(next_gen, Ordering::SeqCst);
    if pool.sleeping.0.load(Ordering::SeqCst) > 0 {
        let _lk = pool.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        pool.park_cv.notify_all();
    }

    // Main thread participates as worker 0; catch unwind so we always wait for workers before returning.
    let main_res = catch_unwind(AssertUnwindSafe(|| loop {
        let j = pool.next_job.0.fetch_add(1, Ordering::Relaxed);
        if j >= n_jobs {
            break;
        }
        f(j);
    }));

    while pool.done.0.load(Ordering::Acquire) < n_workers {
        std::hint::spin_loop();
    }
    if let Err(payload) = main_res {
        std::panic::resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_pool_parallel_for_stress_nested_and_park_wake() {
        // Repeated bursts, idle sleep (exercises park/wake), and nested/concurrent fallback.
        for round in 0..200usize {
            let n = (round % 97) + 1;
            let sum = AtomicUsize::new(0);
            parallel_for(n, |i| {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), n * (n + 1) / 2);
            if round == 50 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        // Nested parallel_for must not deadlock.
        let total = AtomicUsize::new(0);
        parallel_for(16, |i| {
            parallel_for(8, |j| {
                total.fetch_add(i * 8 + j + 1, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 128 * 129 / 2);
    }
}
