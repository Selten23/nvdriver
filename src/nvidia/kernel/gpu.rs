//! PCI probe's Rust-owned preparation state. This is not engine readiness.
use crate::dma::LinuxDma;
use core::{
    cell::{Cell, UnsafeCell},
    ffi::c_void,
    mem,
    ptr::{self, NonNull},
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
};
use nv_rs_core::gpu::vbios_devinit::{P104_100, TESLA_P100};
use nv_rs_core::hardware::{self, BootRegisters};
unsafe extern "C" {
    fn nv_rs_pci_retain_devinit_dma(pci: *mut c_void);
    fn nv_rs_pci_drain_removed_dma(pci: *mut c_void) -> i32;
    fn nv_rs_pci_power_get(pci: *mut c_void) -> i32;
    fn nv_rs_pci_power_put(pci: *mut c_void);
    fn nv_rs_gpu_module_get() -> bool;
    fn nv_rs_gpu_module_put();
    fn nv_rs_is_runtime_kthread() -> bool;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_dsn(pci: *mut c_void) -> u64;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_bar0_info(
        pci: *mut c_void,
        mapped: *mut u64,
        physical: *mut u64,
        bytes: *mut u64,
    ) -> i32;
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProbeInfo {
    pub vendor: u16,
    pub device: u16,
    pub subvendor: u16,
    pub subdevice: u16,
    pub boot0: u32,
    pub boot1: u32,
    pub boot42: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gp100PreAcrCheckpoint {
    pub boot0: u32,
    pub post: u32,
    pub cstatus: u32,
    pub records: u32,
    pub image_decoded_bytes: u32,
    pub metadata_bytes: u32,
    pub signature_mask: u32,
}
/// Immutable facts captured from this driver's actual retained Linux PCI
/// device before publication. The GPU ID is distinct from an RM instance or
/// device-group ID, and from the private generation-tagged storage key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciIdentity {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub is_virtfn: bool,
}
impl PciIdentity {
    /// Exact580 gpuGenerate32BitId value and gpuEncodeDomainBusDevice layout.
    /// Function is deliberately not encoded. The original high-domain Hyper-V
    /// diagnostic is a separate registration prerequisite, not executed here.
    pub const fn gpu_id(self) -> u32 {
        ((self.domain & 0xffff) << 16) | ((self.bus as u32) << 8) | self.slot as u32
    }
    pub const fn domain_bus_device(self) -> u64 {
        ((self.domain as u64) << 32) | ((self.bus as u64) << 8) | self.slot as u64
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DevinitProgress {
    Fresh,
    Idle,
    LaunchIncomplete,
    BusPending,
    DmaRetained,
}

pub struct KernelGpu {
    // One base reference belongs to the PCI driver until removal's last action.
    lifetime: AtomicU32,
    pm: PmState,
    cleanup: Option<Cleanup>,
    pci: NonNull<c_void>,
    dma: Option<LinuxDma>,
    private_owner: bool,
    retained_devinit_dma: Cell<Option<LinuxDma>>,
    devinit_progress: Cell<DevinitProgress>,
    boot: BootRegisters,
    device: u16,
    architecture: u32,
    implementation: u32,
    pci_identity: Option<PciIdentity>,
    // Only the actual operation mutex grants mutable access while leases live.
    // The opaque CPU graph contains no GpuLease back to its own containing GPU.
    software: UnsafeCell<Option<SoftwareOwner>>,
    // Retained stock GP100 HBMPLL coefficient (0 = no pending restore) so a failed
    // shutdown restore or unverified tune cannot drop the factory baseline across opens.
    gp100_hbm_baseline: AtomicU32,
    // Capacity correlated by the cold-owner handoff from two identical FBPA
    // snapshots and CSTATUS. Zero means no handoff; it is not engine readiness.
    gp100_handoff_vram: AtomicU64,
    #[cfg(not(nv_rs_edu_guest))]
    gp104_scratch_preflight: AtomicU64,
    // GP100 runtime fallback reasons already warned about on this bind
    // (`nv_rs_core::gpu::gp100_fallback::Fallback::bit`).
    gp100_fallback_warned: AtomicU32,
}

/// Exact `nv_pm_action_t` values from 580.178.04 `rm_power_management` (`0x6ee4bd0`)
/// and `_nv000816rm`: `0 = HIBERNATE`, `1 = STANDBY`, `2 = RESUME`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmAction {
    Hibernate = 0,
    Standby = 1,
    Resume = 2,
}

impl PmAction {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Hibernate),
            1 => Some(Self::Standby),
            2 => Some(Self::Resume),
            _ => None,
        }
    }
}

/// Bitflags in `PmState::flags`, matching 580.178.04 `NV_FLAG_SUSPENDED`,
/// `_nv000816rm` hibernate flag (`lVar8 + 0x1e0`), and `_nv000768rm` RTD3
/// runtime-suspended flag (`OBJGPU + 0x95b`).
pub const PM_FLAG_SUSPENDED: u32 = 1 << 0;
pub const PM_FLAG_HIBERNATED: u32 = 1 << 1;
pub const PM_FLAG_RUNTIME_SUSPENDED: u32 = 1 << 2;
pub const PM_FLAG_RUNTIME_ENGINES_SAVED: u32 = 1 << 3;

/// Resume output flag bits returned to the Linux PCI PM adapter.
pub const PM_RESUME_FLAG_FROM_HIBERNATE: u32 = 1 << 0;
pub const PM_RESUME_FLAG_RESTART_RUNTIME: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuspendDecision {
    /// Device is already suspended; `suspend_count` was incremented (nested S3/S4).
    Nested,
    /// Caller must notify modeset suspend, quiesce engines, and save PCI state.
    Perform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeDecision {
    /// Device is not suspended; no-op.
    AlreadyRunning,
    /// Nested suspend depth decremented but still > 0; stay suspended.
    NestedRemaining,
    /// Caller must restore PCI state, restart engines if requested, finish resume, and notify modeset.
    Perform {
        from_hibernate: bool,
        restart_runtime: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeSuspendDecision {
    Noop,
    Perform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeResumeDecision {
    Noop,
    Perform { restart_runtime: bool },
}

/// Per-GPU S3/S4 + RTD3 dynamic power management state machine.
pub struct PmState {
    flags: AtomicU32,
    suspend_count: AtomicU32,
    transitions: AtomicU32,
}

impl PmState {
    pub const fn new() -> Self {
        Self {
            flags: AtomicU32::new(0),
            suspend_count: AtomicU32::new(0),
            transitions: AtomicU32::new(0),
        }
    }

    /// Evaluates RTD3 preservation policy via `nv_rs_core::gpu::rtd3_pm::Rtd3PmController`
    /// and records the chosen `VramPreservationMode` in `flags[17:16]`
    /// (1 = SelfRefresh, 2 = EvacuateToSysmem).
    pub fn evaluate_rtd3_policy(&self, used_vram_bytes: u64, active_clients: u32) -> u32 {
        let mut ctrl = nv_rs_core::gpu::rtd3_pm::Rtd3PmController::new();
        let mode = match ctrl.evaluate_rtd3_entry(used_vram_bytes, active_clients) {
            Ok(_) => match ctrl.preservation_mode {
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::None => 0,
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::SelfRefresh => 1,
                nv_rs_core::gpu::rtd3_pm::VramPreservationMode::EvacuateToSysmem => 2,
            },
            Err(_) => 0,
        };
        let prev = self.flags.load(Ordering::Acquire);
        self.flags.store(
            (prev & !(0x3 << 16)) | ((mode & 0x3) << 16),
            Ordering::Release,
        );
        mode
    }

    pub fn flags(&self) -> u32 {
        self.flags.load(Ordering::Acquire)
    }

    pub fn is_suspended(&self) -> bool {
        self.flags() & PM_FLAG_SUSPENDED != 0
    }

    pub fn is_runtime_suspended(&self) -> bool {
        self.flags() & PM_FLAG_RUNTIME_SUSPENDED != 0
    }

    pub fn suspend_count(&self) -> u32 {
        self.suspend_count.load(Ordering::Acquire)
    }

    pub fn transitions(&self) -> u32 {
        self.transitions.load(Ordering::Acquire)
    }

    /// Mirrors 580.178.04 `nvidia_suspend` (`nv.c:4499-4545`) and `_nv000816rm`.
    pub fn begin_suspend(
        &self,
        action: PmAction,
        runtime_was_active: bool,
    ) -> Result<SuspendDecision, i32> {
        if matches!(action, PmAction::Resume) {
            return Err(-22);
        }
        let cur = self.flags.load(Ordering::Acquire);
        if cur & PM_FLAG_SUSPENDED != 0 {
            let incremented =
                self.suspend_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
            return match incremented {
                Ok(_) => Ok(SuspendDecision::Nested),
                Err(_) => Err(-75),
            };
        }
        let mut next = PM_FLAG_SUSPENDED;
        if matches!(action, PmAction::Hibernate) {
            next |= PM_FLAG_HIBERNATED;
        }
        if runtime_was_active || (cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0) {
            next |= PM_FLAG_RUNTIME_ENGINES_SAVED;
        }
        self.flags.store(next, Ordering::Release);
        Ok(SuspendDecision::Perform)
    }

    /// Rolls back a failed `begin_suspend`, matching `nv_pmops_suspend`/`nv_pmops_freeze`.
    pub fn rollback_suspend(&self) {
        self.flags.store(0, Ordering::Release);
        self.suspend_count.store(0, Ordering::Release);
    }

    /// Mirrors 580.178.04 `nvidia_resume` (`nv.c:4575-4594`) and `_nv000816rm`.
    pub fn begin_resume(&self) -> ResumeDecision {
        let cur = self.flags.load(Ordering::Acquire);
        if cur & PM_FLAG_SUSPENDED == 0 {
            return ResumeDecision::AlreadyRunning;
        }
        if self
            .suspend_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .is_ok()
        {
            return ResumeDecision::NestedRemaining;
        }
        ResumeDecision::Perform {
            from_hibernate: cur & PM_FLAG_HIBERNATED != 0,
            restart_runtime: cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0,
        }
    }

    pub fn finish_resume(&self) {
        self.flags.store(0, Ordering::Release);
        self.transitions.fetch_add(1, Ordering::AcqRel);
    }

    /// Mirrors 580.178.04 `rm_transition_dynamic_power(enter=true)` (`0x6ee4ee0`)
    /// and `_nv000768rm`: returns `-EAGAIN` (`-11`) when active leases hold the GPU.
    pub fn runtime_suspend(
        &self,
        active_refs: u32,
        runtime_was_active: bool,
    ) -> Result<RuntimeSuspendDecision, i32> {
        let cur = self.flags.load(Ordering::Acquire);
        if cur & (PM_FLAG_SUSPENDED | PM_FLAG_RUNTIME_SUSPENDED) != 0 {
            return Ok(RuntimeSuspendDecision::Noop);
        }
        if active_refs > 1 {
            return Err(-11);
        }
        let mut next = cur | PM_FLAG_RUNTIME_SUSPENDED;
        if runtime_was_active {
            next |= PM_FLAG_RUNTIME_ENGINES_SAVED;
        }
        self.flags.store(next, Ordering::Release);
        Ok(RuntimeSuspendDecision::Perform)
    }

    /// Mirrors 580.178.04 `rm_transition_dynamic_power(enter=false)` (`0x6ee4ee0`).
    pub fn runtime_resume(&self) -> RuntimeResumeDecision {
        let cur = self.flags.load(Ordering::Acquire);
        if cur & PM_FLAG_SUSPENDED != 0 || cur & PM_FLAG_RUNTIME_SUSPENDED == 0 {
            return RuntimeResumeDecision::Noop;
        }
        let restart_runtime = cur & PM_FLAG_RUNTIME_ENGINES_SAVED != 0;
        self.flags.store(0, Ordering::Release);
        self.transitions.fetch_add(1, Ordering::AcqRel);
        RuntimeResumeDecision::Perform { restart_runtime }
    }
}
/// Linear private per-device CPU graph. Finish releases the instance only AFTER
/// graph children and DMA have closed; failed phases retain the exact owner.
pub(crate) struct SoftwareOwner {
    pub allocation: NonNull<c_void>,
    pub operations: &'static SoftwareOperations,
}
pub(crate) struct SoftwareOperations {
    pub close_children: unsafe fn(NonNull<c_void>) -> Result<(), i32>,
    pub finish: unsafe fn(NonNull<c_void>) -> Result<(), i32>,
}
/// Internal OS-mapping facts, not permission to dereference the kernel address.
/// Actual accesses still go through the owning GPU's checked register backend.
pub struct Bar0Mapping {
    pub kernel_base: core::num::NonZeroU64,
    pub physical: u64,
    pub bytes: u64,
}
const REMOVED: u32 = 1 << 30;
const CLOSED: u32 = 1 << 31;
const REFERENCES: u32 = REMOVED - 1;
#[derive(Clone, Copy)]
struct Cleanup {
    owner: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    retry: unsafe extern "C" fn(*mut c_void),
    operation: Option<Operation>,
}
#[derive(Clone, Copy)]
struct Operation {
    lock: unsafe extern "C" fn(*mut c_void) -> i32,
    unlock: unsafe extern "C" fn(*mut c_void),
}
/// Owns GPU storage lifetime, not hardware readiness or an operational GPU lock.
/// It intentionally is not Send/Sync. Leaking it retains storage/resources.
/// Final Drop runs in a live module context: active VFS/probe/removal callback
/// or a worker joined by module exit. !Send alone does not establish that rule.
pub struct GpuLease {
    raw: NonNull<KernelGpu>,
    pinned_module: bool,
}
impl GpuLease {
    /// # Safety
    /// The caller retains this exact same-GPU operation guard and does not
    /// expose or recursively borrow the software cell. The descriptor owns its
    /// allocation, retains failed cleanup, and contains no self-pinning lease.
    pub(crate) unsafe fn install_software(
        &self,
        guard: &mut LockedGpuRegisters,
        owner: SoftwareOwner,
    ) -> Result<(), (i32, SoftwareOwner)> {
        unsafe {
            if !guard.matches_gpu(self) {
                return Err((-19, owner));
            }
            let slot = &mut *(*self.raw.as_ptr()).software.get();
            if slot.is_some() {
                return Err((-17, owner));
            }
            *slot = Some(owner);
            Ok(())
        }
    }
    /// # Safety
    /// Same scoped-exclusive operation contract as install_software. The
    /// returned allocation is internal typed storage, never a UAPI pointer.
    pub(crate) unsafe fn software_allocation(
        &self,
        guard: &mut LockedGpuRegisters,
        operations: &'static SoftwareOperations,
    ) -> Result<NonNull<c_void>, i32> {
        unsafe {
            if !guard.matches_gpu(self) || self.removed() {
                return Err(-19);
            }
            let owner = (&*(*self.raw.as_ptr()).software.get()).as_ref().ok_or(-2)?;
            if !core::ptr::eq(owner.operations, operations) {
                return Err(-22);
            }
            Ok(owner.allocation)
        }
    }
    /// Exact retained storage identity, including probe generation. Two live
    /// leases prevent either allocation from being freed/reused. This grants
    /// no readiness and remains true for leases to the same retired owner.
    pub fn same_owner(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
    /// Snapshot under the same operation guard used for initialization. This
    /// metadata does not retain a mapping after the GPU lease is dropped and
    /// must never be copied to a userspace control response.
    pub fn bar0_mapping(&self) -> Result<Bar0Mapping, i32> {
        if self.removed() {
            return Err(-19);
        }
        let (mut mapped, mut physical, mut bytes) = (0, 0, 0);
        let error = unsafe {
            nv_rs_pci_bar0_info(
                (*self.raw.as_ptr()).pci.as_ptr(),
                &mut mapped,
                &mut physical,
                &mut bytes,
            )
        };
        if error != 0 {
            return Err(error);
        }
        Ok(Bar0Mapping {
            kernel_base: core::num::NonZeroU64::new(mapped).ok_or(-19)?,
            physical,
            bytes,
        })
    }
    pub fn pci_identity(&self) -> Result<PciIdentity, i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe { (*self.raw.as_ptr()).pci_identity.ok_or(-95) }
    }
    /// State of the diagnostic reservation in this retained owner generation.
    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn gp104_scratch_preflight(&self) -> &AtomicU64 {
        unsafe { &(*self.raw.as_ptr()).gp104_scratch_preflight }
    }

    pub fn boot(&self) -> Result<BootRegisters, i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe { Ok((*self.raw.as_ptr()).boot) }
    }
    /// Returns any retained GP100 HBMPLL baseline still awaiting verified restore.
    pub(crate) fn gp100_hbm_baseline(&self) -> Option<nv_rs_core::gpu::hbm_clock::HbmCoeff> {
        let raw = unsafe {
            (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .load(Ordering::Acquire)
        };
        if raw == 0 {
            None
        } else {
            Some(nv_rs_core::gpu::hbm_clock::HbmCoeff(raw))
        }
    }
    pub(crate) fn gp100_handoff_vram(&self) -> Option<u64> {
        let bytes = unsafe {
            (*self.raw.as_ptr())
                .gp100_handoff_vram
                .load(Ordering::Acquire)
        };
        (bytes != 0).then_some(bytes)
    }
    /// Reserves a module-lifetime baseline retention slot BEFORE any GP100 HBMPLL write.
    /// Returns `false` if the retention table is full (caller must leave the GPU at stock).
    pub(crate) fn reserve_gp100_hbm_slot(&self) -> bool {
        unsafe {
            let Some(id) = (*self.raw.as_ptr()).pci_identity else {
                return false;
            };
            let dsn = nv_rs_pci_dsn((*self.raw.as_ptr()).pci.as_ptr());
            let boot0 = (*self.raw.as_ptr()).boot.boot0;
            reserve_gp100_baseline_slot(id, dsn, boot0)
        }
    }
    /// Releases a previously reserved (uncommitted) GP100 HBMPLL retention slot when no
    /// clock change was applied.
    pub(crate) fn release_unused_gp100_hbm_slot(&self) {
        unsafe {
            if (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .load(Ordering::Acquire)
                != 0
            {
                return;
            }
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                clear_retained_gp100_baseline(id);
            }
        }
    }
    /// Records the stock GP100 HBMPLL baseline if no unrestored baseline is already retained.
    pub(crate) fn record_gp100_hbm_baseline(&self, coeff: nv_rs_core::gpu::hbm_clock::HbmCoeff) {
        if coeff.0 == 0 {
            return;
        }
        unsafe {
            let _ = (*self.raw.as_ptr()).gp100_hbm_baseline.compare_exchange(
                0,
                coeff.0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                let dsn = nv_rs_pci_dsn((*self.raw.as_ptr()).pci.as_ptr());
                let boot0 = (*self.raw.as_ptr()).boot.boot0;
                let _ = retain_gp100_baseline_for_identity(id, dsn, boot0, coeff.0);
            }
        }
    }
    /// Marks `bit` (a GP100 runtime fallback reason) as warned on this bind; true the first
    /// time only, so each reason logs one warning per device and bind.
    pub(crate) fn first_gp100_fallback_warning(&self, bit: u32) -> bool {
        let previous = unsafe {
            (*self.raw.as_ptr())
                .gp100_fallback_warned
                .fetch_or(bit, Ordering::AcqRel)
        };
        previous & bit == 0
    }
    /// Clears the retained GP100 HBMPLL baseline once hardware restore has been verified.
    pub(crate) fn clear_gp100_hbm_baseline(&self) {
        unsafe {
            (*self.raw.as_ptr())
                .gp100_hbm_baseline
                .store(0, Ordering::Release);
            if let Some(id) = (*self.raw.as_ptr()).pci_identity {
                clear_retained_gp100_baseline(id);
            }
        }
    }
    /// # Safety
    /// storage is pinned until its installed cleanup callback destroys it.
    /// Caller serializes first lookup with PCI removal/close, or holds another
    /// lease. No whole-object &mut reference may coexist with active leases.
    /// Caller executes in an active module context (file/probe/removal, or an
    /// exit-joined worker); release of the final module reference occurs there.
    pub unsafe fn acquire_pinned(storage: *mut KernelGpu) -> Result<Self, i32> {
        unsafe {
            if !valid(storage) {
                return Err(-22);
            }
            let pin_module = !nv_rs_is_runtime_kthread();
            if pin_module && !nv_rs_gpu_module_get() {
                return Err(-19);
            }
            let counter = &*ptr::addr_of!((*storage).lifetime);
            let acquired = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                if state & (REMOVED | CLOSED) != 0
                    || state & REFERENCES == 0
                    || state & REFERENCES == REFERENCES
                {
                    None
                } else {
                    Some(state + 1)
                }
            });
            if let Err(state) = acquired {
                if pin_module {
                    nv_rs_gpu_module_put();
                }
                return Err(
                    if state & (REMOVED | CLOSED) != 0 || state & REFERENCES == 0 {
                        -19
                    } else {
                        -75
                    },
                );
            }
            if (*storage).cleanup.is_none() {
                release(storage);
                if pin_module {
                    nv_rs_gpu_module_put();
                }
                return Err(-95);
            }
            Ok(Self {
                raw: NonNull::new_unchecked(storage),
                pinned_module: pin_module,
            })
        }
    }
    pub fn try_clone(&self) -> Result<Self, i32> {
        unsafe { Self::acquire_pinned(self.raw.as_ptr()) }
    }
    pub fn hardware_ready(&self) -> bool {
        unsafe {
            let p = self.raw.as_ptr();
            (&*ptr::addr_of!((*p).lifetime)).load(Ordering::Acquire) & (REMOVED | CLOSED) == 0
                && (*p).hardware_ready()
        }
    }
    pub(crate) fn is_private(&self) -> bool {
        unsafe { (*self.raw.as_ptr()).private_owner }
    }

    #[cfg(test)]
    pub(crate) fn has_dma_for_test(&self) -> bool {
        unsafe { (*self.raw.as_ptr()).dma.is_some() }
    }

    pub fn matches_pci(&self, pci: *mut c_void) -> bool {
        self.pci_token() == pci
    }
    pub(crate) fn pci_token(&self) -> *mut c_void {
        unsafe { (*self.raw.as_ptr()).pci.as_ptr() }
    }
    pub(crate) fn matches_storage(&self, storage: *mut KernelGpu) -> bool {
        self.raw.as_ptr() == storage
    }
    /// Acquire adapter power before entering the RM thread and API phases.
    /// # Safety
    /// The caller holds the device-open gate. Removal joins that gate before
    /// disabling PCI access. The lease pins the PCI owner through power put.
    pub(crate) unsafe fn with_open_power<R>(&self, body: impl FnOnce() -> R) -> Result<R, i32> {
        unsafe {
            self.identity()?;
            let _power = PowerReference::acquire((*self.raw.as_ptr()).pci)?;
            self.identity()?;
            Ok(body())
        }
    }
    /// Immutable boot-derived architecture/implementation admitted at probe.
    /// GV100 uses raw0x14, not RM control-architecture0x140. This does not prove
    /// PF/VF runtime selection, actual HAL factory construction, or readiness.
    pub fn identity(&self) -> Result<(u32, u32), i32> {
        if self.removed() {
            return Err(-19);
        }
        unsafe {
            let gpu = self.raw.as_ptr();
            Ok(((*gpu).architecture, (*gpu).implementation))
        }
    }
    pub(crate) fn device(&self) -> Result<u16, i32> {
        if self.removed() {
            return Err(-19);
        }
        Ok(unsafe { (*self.raw.as_ptr()).device })
    }
    fn removed(&self) -> bool {
        unsafe {
            (&*ptr::addr_of!((*self.raw.as_ptr()).lifetime)).load(Ordering::Acquire)
                & (REMOVED | CLOSED)
                != 0
        }
    }
    /// Acquire an owned process-context register backend. The GPU cleanup
    /// owner retains its PCI lease until this cloned GPU/module lease drains.
    /// This does not establish engine readiness or acquire a HAL operation lock.
    ///
    /// # Safety
    /// Caller selects the actual physical HAL and holds its operation/access
    /// policy lock for subsequent register sequences. Register writes must be
    /// valid for actual GPU initialization/mapping/IRQ state; this guard grants
    /// lifetime only. Removal must quiesce engines/IRQs before owner teardown.
    /// Preserve an active module execution context through final guard Drop,
    /// exactly as required for the underlying GpuLease.
    pub unsafe fn register_io(&self) -> Result<GpuRegisters, i32> {
        let gpu = self.try_clone()?;
        Ok(GpuRegisters { gpu })
    }
    /// Acquire this owner's process-context sequence mutex and an owned GPU
    /// lease. Removal blocks new acquisitions, then drains this mutex before
    /// marking PCI removed. Recursive acquisition on the same task is forbidden.
    ///
    /// # Safety
    /// Same actual HAL/access-policy and module-context requirements as
    /// register_io. The mutex serializes this owner's operations only; it is
    /// not the original RM global/multi-GPU lock hierarchy or a readiness token.
    /// Must run in sleepable context, with no spinlock or RCU read-side section.
    /// Drop must occur on the acquiring task. Registry/operation/PCI lock order
    /// must be consistent; do not acquire a removal-held registry lock inside.
    pub unsafe fn lock_register_io(&self) -> Result<LockedGpuRegisters, i32> {
        unsafe {
            let registers = self.register_io()?;
            let cleanup = (*registers.gpu.raw.as_ptr()).cleanup.ok_or(-95)?;
            let operation = cleanup.operation.ok_or(-95)?;
            let status = (operation.lock)(cleanup.owner);
            if status != 0 {
                return Err(status);
            }
            // Acquisition may have slept while removal marked GPU removed.
            if registers.gpu.removed() {
                (operation.unlock)(cleanup.owner);
                return Err(-19);
            }
            Ok(LockedGpuRegisters {
                registers,
                owner: cleanup.owner,
                unlock: operation.unlock,
            })
        }
    }
}

pub struct LockedGpuRegisters {
    registers: GpuRegisters,
    owner: *mut c_void,
    unlock: unsafe extern "C" fn(*mut c_void),
}
struct PowerReference(NonNull<c_void>);
impl PowerReference {
    unsafe fn acquire(pci: NonNull<c_void>) -> Result<Self, i32> {
        unsafe {
            let status = nv_rs_pci_power_get(pci.as_ptr());
            if status != 0 {
                return Err(status);
            }
            Ok(Self(pci))
        }
    }
}
impl Drop for PowerReference {
    fn drop(&mut self) {
        unsafe { nv_rs_pci_power_put(self.0.as_ptr()) };
    }
}

impl LockedGpuRegisters {
    /// Execute a sleepable adapter operation under a temporary PCI runtime
    /// power reference. The reference is always released before unlocking.
    /// # Safety
    /// The caller has admitted this device for PCI runtime resume. Hardware
    /// callbacks must not reacquire this operation mutex. This does not
    /// establish GPU engine readiness or implement the RM power policy.
    pub unsafe fn with_power<R>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, i32> {
        unsafe {
            self.registers.gpu.identity()?;
            let pci = (*self.registers.gpu.raw.as_ptr()).pci;
            let _power = PowerReference::acquire(pci)?;
            self.registers.gpu.identity()?;
            Ok(operation(self))
        }
    }

    /// Exact retained owner identity only; this grants no hardware readiness.
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        self.registers.gpu.same_owner(gpu)
    }
    pub(crate) fn pci_token(&self) -> *mut c_void {
        self.registers.gpu.pci_token()
    }
    /// A new lease on this owner (for a registration that outlives the lock, such as a timer).
    pub(crate) fn lease(&self) -> Result<GpuLease, i32> {
        self.registers.gpu.try_clone()
    }
    pub(crate) fn devinit_progress(&self) -> &Cell<DevinitProgress> {
        unsafe { &(*self.registers.gpu.raw.as_ptr()).devinit_progress }
    }
    pub(crate) fn retain_devinit_dma(&mut self, dma: LinuxDma) {
        unsafe {
            let gpu = self.registers.gpu.raw.as_ptr();
            (*gpu).retained_devinit_dma.set(Some(dma));
            (*gpu).devinit_progress.set(DevinitProgress::DmaRetained);
            nv_rs_pci_retain_devinit_dma((*gpu).pci.as_ptr());
        }
    }
    pub(crate) fn probe_inputs(&self) -> Result<(PciIdentity, BootRegisters), i32> {
        Ok((
            self.registers.gpu.pci_identity()?,
            self.registers.gpu.boot()?,
        ))
    }
    pub fn read(&mut self, offset: u32) -> Result<u32, i32> {
        self.registers.read(offset)
    }
    pub fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        self.registers.write(offset, value)
    }
}
impl Drop for LockedGpuRegisters {
    fn drop(&mut self) {
        // Rust drops registers afterwards: release the embedded C mutex before
        // the final GPU lease can destroy its containing owner/storage.
        unsafe { (self.unlock)(self.owner) }
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for LockedGpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        self.read(offset).map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        self.write(offset, value)
            .map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
}

/// Owns GPU storage, the transitive PCI lease and module code through every
/// process-context MMIO call. No raw PCI pointer or escaping LinuxPci lease is
/// exposed. Non-Send/non-Sync, like its GpuLease. Same final module-context
/// contract as GpuLease applies to Drop. HAL/RMW serialization stays required.
pub struct GpuRegisters {
    gpu: GpuLease,
}
impl GpuRegisters {
    pub fn read(&mut self, offset: u32) -> Result<u32, i32> {
        if self.gpu.removed() {
            return Err(-19);
        }
        let pci = unsafe { (*self.gpu.raw.as_ptr()).pci.as_ptr() };
        let mut value = 0;
        let status = unsafe { nv_rs_pci_read32(pci, u64::from(offset), &mut value) };
        if status == 0 {
            Ok(value)
        } else {
            Err(status)
        }
    }
    pub fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        if self.gpu.removed() {
            return Err(-19);
        }
        let pci = unsafe { (*self.gpu.raw.as_ptr()).pci.as_ptr() };
        match unsafe { nv_rs_pci_write32(pci, u64::from(offset), value) } {
            0 => Ok(()),
            error => Err(error),
        }
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for GpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        self.read(offset).map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        self.write(offset, value)
            .map_err(|_| nv_rs_abi::NvStatus(0xffff))
    }
}
impl Drop for GpuLease {
    fn drop(&mut self) {
        unsafe {
            release(self.raw.as_ptr());
            if self.pinned_module {
                nv_rs_gpu_module_put();
            }
        }
    }
}
/// Caller consumes exactly one live reference and makes no further storage access.
unsafe fn release(storage: *mut KernelGpu) {
    unsafe {
        let previous = (&*ptr::addr_of!((*storage).lifetime)).fetch_sub(1, Ordering::AcqRel);
        if previous & REFERENCES == 1 && previous & REMOVED != 0 {
            finish_removed(storage);
        }
    }
}
unsafe fn finish_removed(storage: *mut KernelGpu) {
    unsafe {
        if (&*ptr::addr_of!((*storage).lifetime))
            .compare_exchange(
                REMOVED,
                REMOVED | CLOSED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        // No live lease or driver reference exists now. Only here may &mut form.
        let result = (&mut *storage).close_resources();
        let cleanup = (*storage).cleanup;
        if result.is_ok() {
            ptr::drop_in_place(storage);
            if let Some(c) = cleanup {
                (c.destroy)(c.owner);
            }
        } else {
            // Transfer a reference to the cleanup worker before scheduling it.
            (&*ptr::addr_of!((*storage).lifetime)).store(REMOVED | 1, Ordering::Release);
            if let Some(c) = cleanup {
                (c.retry)(c.owner);
            }
        }
    }
}
impl KernelGpu {
    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn has_gp104_preflight(&self) -> bool {
        self.gp104_scratch_preflight.load(Ordering::Acquire) != 0
    }

    #[cfg(not(nv_rs_edu_guest))]
    pub(crate) fn live_gp104_reservation(&self) -> Option<nv_rs_core::mmu::vram::Range> {
        if self.lifetime.load(Ordering::Acquire) & (REMOVED | CLOSED) != 0 {
            return None;
        }
        crate::gp104_preflight::registered_range(
            self.gp104_scratch_preflight.load(Ordering::Acquire),
        )
    }

    /// # Safety
    /// pci is an owning Linux nv_rs_pci lease for the device described by info.
    /// The caller serializes probe/remove and has not enabled engine DMA/IRQs.
    pub unsafe fn prepare(pci: *mut c_void, info: ProbeInfo) -> Result<Self, i32> {
        unsafe { Self::prepare_inner(pci, info, false) }
    }

    unsafe fn prepare_inner(pci: *mut c_void, info: ProbeInfo, private_owner: bool) -> Result<Self, i32> {
        // The private owner is the dedicated diagnostic driver for one validated board at
        // one BDF: the device ids are the named Pascal ones, the subdevice/boot0 pairs pin
        // the exact board and slot a private reservation was qualified on. This is a
        // separate decision from the shared first-open gate in `devinit_bringup`; opening
        // that gate for the P104-100 does not admit it here, and it must not.
        if private_owner
            && !matches!(
                (info.vendor, info.device, info.subvendor, info.subdevice, info.boot0),
                (0x10de, P104_100, 0x10de, 0x1237, 0x1340_00a1)
                    | (0x10de, TESLA_P100, 0x10de, 0x118f, 0x1300_00a1)
            )
        {
            return Err(-19);
        }

        unsafe {
            if pci.is_null()
                || info.vendor != 0x10de
                || hardware::product(info.device, info.subvendor, info.subdevice).is_none()
            {
                return Err(-19);
            }
            if info.boot0 & info.boot42 == u32::MAX {
                return Err(-19);
            }
            let architecture = (info.boot42 >> 24) & 63;
            let implementation = (info.boot42 >> 20) & 15;
            let soc = hardware::soc_key(info.boot0);
            // Tuple admission does not establish a live HAL factory or hardware
            // state. Never fabricate factory slots/readiness from this match.
            if !hardware::CHIPS.iter().any(|t| {
                if t.soc == 0 {
                    info.boot42 != 0
                        && t.architecture != 0
                        && t.architecture == architecture
                        && t.implementation == implementation
                } else {
                    t.soc == soc
                }
            }) {
                return Err(-95);
            }
            // Original PCI probe begins with a conservative 32-bit DMA mask. A
            // verified chip/platform capability must widen it before wider use.
            let dma = if private_owner {
                None
            } else {
                Some(LinuxDma::from_owned_pci(pci, 32).map_err(|e| e.0)?)
            };
            Ok(Self {
                lifetime: AtomicU32::new(1),
                pm: PmState::new(),
                cleanup: None,
                pci: NonNull::new_unchecked(pci),
                dma,
                private_owner,
                retained_devinit_dma: Cell::new(None),
                devinit_progress: Cell::new(DevinitProgress::Fresh),
                boot: BootRegisters {
                    boot0: info.boot0,
                    boot1: info.boot1,
                    boot42: info.boot42,
                },
                device: info.device,
                architecture,
                implementation,
                pci_identity: None,
                software: UnsafeCell::new(None),
                gp100_hbm_baseline: AtomicU32::new(0),
                gp100_handoff_vram: AtomicU64::new(0),
                #[cfg(not(nv_rs_edu_guest))]
                gp104_scratch_preflight: AtomicU64::new(0),
                gp100_fallback_warned: AtomicU32::new(0),
            })
        }
    }
    pub fn close(&mut self) -> Result<(), i32> {
        // For ordinary exclusively-owned Rust values only. Pinned C storage
        // uses nv_rs_gpu_close, which checks references BEFORE forming &mut.
        if self.cleanup.is_some() {
            return Err(-16);
        }
        claim_base_close(&self.lifetime)?;
        let result = self.close_resources();
        if result.is_err() {
            self.lifetime.store(1, Ordering::Release);
        }
        result
    }
    fn close_resources(&mut self) -> Result<(), i32> {
        let pending_hbm = self.gp100_hbm_baseline.load(Ordering::Acquire);
        if pending_hbm != 0 {
            let dsn = unsafe { nv_rs_pci_dsn(self.pci.as_ptr()) };
            let retained = match self.pci_identity {
                Some(id) => {
                    retain_gp100_baseline_for_identity(id, dsn, self.boot.boot0, pending_hbm)
                }
                None => false,
            };
            if !retained {
                // Never free the only copy of an unrestored stock coefficient if retention failed.
                return Err(-5);
            }
        }
        if let Some(owner) = self.software.get_mut().as_ref() {
            unsafe { (owner.operations.close_children)(owner.allocation)? };
        }
        self.close_dma()?;
        if let Some(owner) = self.software.get_mut().as_ref() {
            unsafe { (owner.operations.finish)(owner.allocation)? };
            *self.software.get_mut() = None;
        }
        Ok(())
    }
    fn close_dma(&mut self) -> Result<(), i32> {
        if let Some(dma) = self.retained_devinit_dma.get_mut().as_mut() {
            let status = unsafe { nv_rs_pci_drain_removed_dma(self.pci.as_ptr()) };
            if status != 0 {
                return Err(status);
            }
            unsafe { dma.force_close() }.map_err(|error| error.0)?;
            self.retained_devinit_dma.set(None);
        }
        let Some(dma) = self.dma.take() else {
            return Ok(());
        };
        match dma.close() {
            Ok(()) => Ok(()),
            Err(failure) => {
                self.dma = Some(failure.backend);
                Err(failure.error.0)
            }
        }
    }
    pub const fn hardware_ready(&self) -> bool {
        false
    }
    pub const fn boot(&self) -> BootRegisters {
        self.boot
    }
    pub const fn device(&self) -> u16 {
        self.device
    }
    pub const fn architecture(&self) -> (u32, u32) {
        (self.architecture, self.implementation)
    }
    /// Writes `self` field-by-field into uninitialized `storage` so LLVM never
    /// synthesizes a bulk `memcpy` call (forbidden by the kernel module gate).
    unsafe fn write_into(self, storage: *mut Self) {
        unsafe {
            ptr::write(ptr::addr_of_mut!((*storage).lifetime), self.lifetime);
            ptr::write(ptr::addr_of_mut!((*storage).pm), self.pm);
            ptr::write(ptr::addr_of_mut!((*storage).cleanup), self.cleanup);
            ptr::write(ptr::addr_of_mut!((*storage).pci), self.pci);
            ptr::write(ptr::addr_of_mut!((*storage).dma), self.dma);
            ptr::write(ptr::addr_of_mut!((*storage).private_owner), self.private_owner);
            ptr::write(
                ptr::addr_of_mut!((*storage).retained_devinit_dma),
                self.retained_devinit_dma,
            );
            ptr::write(ptr::addr_of_mut!((*storage).devinit_progress), self.devinit_progress);
            ptr::write(ptr::addr_of_mut!((*storage).boot), self.boot);
            ptr::write(ptr::addr_of_mut!((*storage).device), self.device);
            ptr::write(
                ptr::addr_of_mut!((*storage).architecture),
                self.architecture,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).implementation),
                self.implementation,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).pci_identity),
                self.pci_identity,
            );
            ptr::write(ptr::addr_of_mut!((*storage).software), self.software);
            ptr::write(
                ptr::addr_of_mut!((*storage).gp100_hbm_baseline),
                self.gp100_hbm_baseline,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).gp100_handoff_vram),
                self.gp100_handoff_vram,
            );
            #[cfg(not(nv_rs_edu_guest))]
            ptr::write(
                ptr::addr_of_mut!((*storage).gp104_scratch_preflight),
                self.gp104_scratch_preflight,
            );
            ptr::write(
                ptr::addr_of_mut!((*storage).gp100_fallback_warned),
                self.gp100_fallback_warned,
            );
        }
    }
}

/// # Safety
/// The C probe exclusively owns valid initialized storage, before publishing
/// any registry entry or exposing a lease. Facts come from its retained PCI
/// device. No lookup or other reference to storage may race this initialization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_set_probe_identity(
    storage: *mut KernelGpu,
    domain: u32,
    bus: u32,
    slot: u32,
    function: u32,
    flags: u32,
) -> i32 {
    unsafe {
        if !valid(storage) || bus > 255 || slot > 31 || function > 7 || flags & !1 != 0 {
            return -22;
        }
        if (*storage).lifetime.load(Ordering::Acquire) != 1 {
            return -16;
        }
        if (*storage).pci_identity.is_some() {
            return -17;
        }
        let id = PciIdentity {
            domain,
            bus: bus as u8,
            slot: slot as u8,
            function: function as u8,
            is_virtfn: flags & 1 != 0,
        };
        (*storage).pci_identity = Some(id);
        let dsn = nv_rs_pci_dsn((*storage).pci.as_ptr());
        let boot0 = (*storage).boot.boot0;
        let retained = load_retained_gp100_baseline_verified(id, dsn, boot0);
        if retained != 0 {
            let _ = (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).compare_exchange(
                0,
                retained,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        0
    }
}
fn claim_base_close(counter: &AtomicU32) -> Result<(), i32> {
    counter
        .compare_exchange(1, CLOSED, Ordering::AcqRel, Ordering::Acquire)
        .map(|_| ())
        .map_err(|state| if state & CLOSED != 0 { -22 } else { -16 })
}
fn valid<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize).is_multiple_of(mem::align_of::<T>())
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_state_size() -> usize {
    mem::size_of::<KernelGpu>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gpu_state_align() -> usize {
    mem::align_of::<KernelGpu>()
}
/// # Safety
/// Pointers refer to correctly sized kernel allocations; storage is uninitialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_prepare(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
) -> i32 {
    unsafe {
        if !valid(info) || !valid(storage) {
            return -22;
        }
        match KernelGpu::prepare(pci, ptr::read(info)) {
            Ok(gpu) => {
                gpu.write_into(storage);
                0
            }
            Err(error) => error,
        }
    }
}
/// # Safety
/// Same storage/PCI contract as prepare; owner callbacks remain live until the
/// final GPU reference is destroyed, and destroy frees this pinned storage.
/// Optional lock/unlock are supplied as a pair. A nonzero lock result must not
/// retain its mutex; success must remain locked until the matching unlock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_prepare_owned(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
    lock: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    unlock: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i32 {
    unsafe { prepare_owned(pci, info, storage, owner, destroy, retry, lock, unlock, false) }
}

/// # Safety
/// Same ownership contract as nv_rs_gpu_prepare_owned. Caller holds the exact
/// exclusive PCI lease for the GP100 or GP104, establishes the required POST
/// state, and keeps PCI bus mastering disabled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_prepare_private_owned(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
    lock: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    unlock: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i32 {
    unsafe { prepare_owned(pci, info, storage, owner, destroy, retry, lock, unlock, true) }
}

unsafe fn prepare_owned(
    pci: *mut c_void,
    info: *const ProbeInfo,
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
    lock: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    unlock: Option<unsafe extern "C" fn(*mut c_void)>,
    private_owner: bool,
) -> i32 {
    unsafe {
        if !valid(info) || !valid(storage) || owner.is_null() {
            return -22;
        }
        let (Some(destroy), Some(retry)) = (destroy, retry) else {
            return -22;
        };
        let operation = match (lock, unlock) {
            (Some(lock), Some(unlock)) => Some(Operation { lock, unlock }),
            (None, None) => None,
            _ => return -22,
        };
        if private_owner && operation.is_none() {
            return -22;
        }
        match KernelGpu::prepare_inner(pci, ptr::read(info), private_owner) {
            Ok(mut gpu) => {
                gpu.cleanup = Some(Cleanup {
                    owner,
                    destroy,
                    retry,
                    operation,
                });
                gpu.write_into(storage);
                0
            }
            Err(error) => error,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gp100_capture_handoff_snapshot(
    context: *mut c_void,
    read32: Option<unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32>,
    owner_cookie: u64,
    pci_cookie: u64,
    output: *mut nv_rs_core::gpu::gp100_runtime_handoff::Snapshot,
) -> i32 {
    unsafe {
        let Some(read32) = read32 else { return -22 };
        if context.is_null() || output.is_null() || owner_cookie == 0 || pci_cookie == 0 {
            return -22;
        }
        match nv_rs_core::gpu::gp100_runtime_handoff::capture(
            owner_cookie,
            pci_cookie,
            |register| {
                let mut value = 0u32;
                (read32(context, register, &mut value) == 0).then_some(value)
            },
        ) {
            Ok(snapshot) => {
                ptr::write(output, snapshot);
                0
            }
            Err(_) => -5,
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_qualify_private_gp100_handoff(
    pci: *mut c_void,
    storage: *mut KernelGpu,
    owner_cookie: u64,
    first: *const nv_rs_core::gpu::gp100_runtime_handoff::Snapshot,
    second: *const nv_rs_core::gpu::gp100_runtime_handoff::Snapshot,
    admitted_bytes: *mut u64,
) -> i32 {
    unsafe {
        if !valid(storage) || !valid(first) || !valid(second)
            || admitted_bytes.is_null() || pci.is_null() || owner_cookie == 0 {
            return -22;
        }
        let evidence = match nv_rs_core::gpu::gp100_runtime_handoff::validate_pair(&*first, &*second) {
            Ok(evidence) => evidence,
            Err(_) => return -5,
        };
        if evidence.owner_cookie != owner_cookie || evidence.pci_cookie != pci as usize as u64 {
            return -18;
        }
        let gpu = &*storage;
        if gpu.lifetime.load(Ordering::Acquire) != 1
            || gpu.cleanup.is_none()
            || !gpu.private_owner
            || gpu.pci.as_ptr() != pci
            || gpu.dma.is_some()
            || gpu.device != 0x15f8
            || gpu.boot.boot0 != nv_rs_core::gpu::gp100_runtime_handoff::GP100_BOOT0
        {
            return -18;
        }
        if gpu.gp100_handoff_vram.compare_exchange(
            0, evidence.bytes, Ordering::AcqRel, Ordering::Acquire
        ).is_err() {
            return -16;
        }
        ptr::write(admitted_bytes, evidence.bytes);
        0
    }
}

#[unsafe(no_mangle)]
#[cfg(not(test))]
pub unsafe extern "C" fn nv_rs_gpu_private_gp100_pre_acr_check(
    storage: *mut KernelGpu,
    pci: *mut c_void,
    output: *mut Gp100PreAcrCheckpoint,
) -> i32 {
    unsafe {
        if !valid(storage) || pci.is_null() || output.is_null() {
            return -22;
        }
        let gpu = &*storage;
        if gpu.lifetime.load(Ordering::Acquire) != 1
            || !gpu.private_owner
            || gpu.pci.as_ptr() != pci
            || gpu.dma.is_some()
            || gpu.device != 0x15f8
        {
            return -18;
        }
        let qualified = gpu.gp100_handoff_vram.load(Ordering::Acquire);
        let sample = || -> Result<nv_rs_core::gpu::gp100_pre_acr::Sample, i32> {
            let mut values = [0u32; 3];
            for (index, register) in [0u64, 0x0002_240c, 0x0010_0ce0]
                .into_iter()
                .enumerate()
            {
                let status = nv_rs_pci_read32(pci, register, &mut values[index]);
                if status != 0 {
                    return Err(status);
                }
            }
            Ok(nv_rs_core::gpu::gp100_pre_acr::Sample {
                boot0: values[0],
                post: values[1],
                cstatus: values[2],
            })
        };
        let first = match sample() { Ok(value) => value, Err(error) => return error };
        let second = match sample() { Ok(value) => value, Err(error) => return error };
        let accepted = match nv_rs_core::gpu::gp100_pre_acr::validate(first, second, qualified) {
            Ok(accepted) => accepted,
            Err(_) => return -5,
        };
        // The firmware loader may sleep, but no BAR0/register lock or DMA owner
        // is held. This validates inputs only; no Falcon is started.
        let loaded = match crate::firmware_pack::LoadedPack::request_legacy(
            pci,
            nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100,
        ) {
            Ok(loaded) => loaded,
            Err(crate::firmware_pack::Error::Request(error)) => return error,
            Err(crate::firmware_pack::Error::Format(_)) => return -22,
        };
        let pack = match loaded.pack() {
            Ok(pack) => pack,
            Err(_) => return -22,
        };
        let inventory = match nv_rs_core::gpu::firmware_pack::gp100_acr_inventory(&pack) {
            Ok(inventory) => inventory,
            Err(_) => return -2,
        };
        ptr::write(output, Gp100PreAcrCheckpoint {
            boot0: accepted.boot0,
            post: accepted.post,
            cstatus: accepted.cstatus,
            records: inventory.records,
            image_decoded_bytes: inventory.image_decoded_bytes,
            metadata_bytes: inventory.metadata_bytes,
            signature_mask: inventory.signature_mask,
        });
        0
    }
}

#[unsafe(no_mangle)]
#[cfg(not(test))]
pub unsafe extern "C" fn nv_rs_gpu_private_gp100_signed_acr_checkpoint(
    storage: *mut KernelGpu,
    pci: *mut c_void,
    output: *mut crate::adapter_start::Gp100SignedAcrCheckpoint,
) -> i32 {
    unsafe {
        if !valid(storage) || pci.is_null() || output.is_null() {
            return -22;
        }
        let gpu = &*storage;
        if gpu.lifetime.load(Ordering::Acquire) != 1
            || !gpu.private_owner
            || gpu.pci.as_ptr() != pci
            || gpu.dma.is_some()
            || gpu.device != 0x15f8
            || gpu.gp100_handoff_vram.load(Ordering::Acquire) != 16u64 << 30
        {
            return -18;
        }
        let lease = match GpuLease::acquire_pinned(storage) {
            Ok(lease) => lease,
            Err(error) => return error,
        };
        match crate::adapter_start::run_gp100_private_signed_acr_checkpoint(&lease) {
            Ok(checkpoint) => {
                ptr::write(output, checkpoint);
                0
            }
            Err(error) => error,
        }
    }
}

#[unsafe(no_mangle)]
#[cfg(not(test))]
pub unsafe extern "C" fn nv_rs_gpu_private_gp100_signature_proof(
    storage: *mut KernelGpu,
    pci: *mut c_void,
    output: *mut nv_rs_core::gpu::gp100_signature_selector::Sample,
) -> i32 {
    unsafe {
        if !valid(storage) || pci.is_null() || output.is_null() {
            return -22;
        }
        let gpu = &*storage;
        if gpu.lifetime.load(Ordering::Acquire) != 1
            || !gpu.private_owner
            || gpu.pci.as_ptr() != pci
            || gpu.dma.is_some()
            || gpu.device != 0x15f8
            || gpu.gp100_handoff_vram.load(Ordering::Acquire) != 16u64 << 30
        {
            return -18;
        }
        let lease = match GpuLease::acquire_pinned(storage) {
            Ok(lease) => lease,
            Err(error) => return error,
        };
        let mut registers = match lease.lock_register_io() {
            Ok(registers) => registers,
            Err(error) => return error,
        };
        match nv_rs_core::gpu::gp100_signature_selector::capture_pair(&mut registers) {
            Ok(proof) => {
                ptr::write(output, proof);
                0
            }
            Err(nv_rs_core::gpu::gp100_signature_selector::Error::Changed) => -11,
            Err(_) => -5,
        }
    }
}

/// # Safety
/// Storage is live through a base reference or lease; caller serializes legacy
/// base close with first lookup. Managed owner storage always returns Busy and
/// must use owner_remove/final-reference cleanup. Unmanaged quiescent storage
/// may be destroyed on success. No &mut is formed on the Busy path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_close(storage: *mut KernelGpu) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        if (*storage).cleanup.is_some() {
            return -16;
        }
        if let Err(e) = claim_base_close(&*ptr::addr_of!((*storage).lifetime)) {
            return e;
        }
        match (&mut *storage).close_resources() {
            Ok(()) => {
                ptr::drop_in_place(storage);
                0
            }
            Err(e) => {
                (&*ptr::addr_of!((*storage).lifetime)).store(1, Ordering::Release);
                e
            }
        }
    }
}
/// # Safety
/// Called only during exclusive probe setup before publishing storage/leases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_set_cleanup(
    storage: *mut KernelGpu,
    owner: *mut c_void,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    retry: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i32 {
    unsafe {
        if !valid(storage) || owner.is_null() {
            return -22;
        }
        let (Some(destroy), Some(retry)) = (destroy, retry) else {
            return -22;
        };
        if (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire) != 1 {
            return -16;
        }
        if (*storage).cleanup.is_some() {
            return -16;
        }
        ptr::write(
            ptr::addr_of_mut!((*storage).cleanup),
            Some(Cleanup {
                owner,
                destroy,
                retry,
                operation: None,
            }),
        );
        0
    }
}
/// # Safety
/// Driver still owns its base reference. Blocks new acquisitions/readiness.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_mark_removed(storage: *mut KernelGpu) {
    unsafe {
        (&*ptr::addr_of!((*storage).lifetime)).fetch_or(REMOVED, Ordering::AcqRel);
    }
}

/// Validate the retained private driver's base without taking a new lease.
/// The caller owns that base and the PCI token for the whole call. This is
/// intentionally usable after REMOVED was set by a failed terminal teardown.
pub(crate) unsafe fn private_owner_matches(storage: *mut KernelGpu, pci: *mut c_void) -> bool {
    unsafe {
        valid(storage)
            && !pci.is_null()
            && (*storage).private_owner
            && (*storage).pci.as_ptr() == pci
    }
}
/// # Safety
/// PCI/IRQ access has been quiesced/marked removed. Consume the driver base
/// reference exactly once, as the caller's LAST access to its cleanup context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_release_driver(storage: *mut KernelGpu) {
    unsafe {
        nv_rs_gpu_mark_removed(storage);
        release(storage);
    }
}
/// # Safety
/// Called by the serialized cleanup worker holding the retained retry reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_retry_cleanup(storage: *mut KernelGpu) {
    unsafe {
        release(storage);
    }
}

struct DirectPciRegIo(*mut c_void);

impl nv_rs_core::gpu::registers::RegisterIo for DirectPciRegIo {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        let mut value = 0u32;
        if unsafe { nv_rs_pci_read32(self.0, u64::from(offset), &mut value) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        if unsafe { nv_rs_pci_write32(self.0, u64::from(offset), value) } != 0 {
            return Err(nv_rs_abi::NvStatus(0x40));
        }
        Ok(())
    }
}

struct RetainedGp100Baseline {
    bdf_key: AtomicU64,
    dsn: AtomicU64,
    boot0: AtomicU32,
    baseline: AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_RETAINED_GP100: RetainedGp100Baseline = RetainedGp100Baseline {
    bdf_key: AtomicU64::new(0),
    dsn: AtomicU64::new(0),
    boot0: AtomicU32::new(0),
    baseline: AtomicU32::new(0),
};

/// Module-lifetime table (32 slots, matching the C runtime owner table) preserving unrestored
/// GP100 stock HBMPLL baselines across PCI removal/re-probe. Recovery on re-probe requires a
/// verified non-zero PCIe Device Serial Number (DSN) and matching `PMC_BOOT_0` so a replacement
/// card at the same PCI BDF can never inherit another card's HBM coefficient.
static RETAINED_GP100_BASELINES: [RetainedGp100Baseline; 32] = [EMPTY_RETAINED_GP100; 32];

const fn gp100_bdf_key(id: PciIdentity) -> u64 {
    (1u64 << 63)
        | ((id.domain as u64) << 16)
        | ((id.bus as u64) << 8)
        | ((id.slot as u64) << 3)
        | (id.function as u64)
}

fn reserve_gp100_baseline_slot(id: PciIdentity, dsn: u64, boot0: u32) -> bool {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            return true;
        }
    }
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            slot.baseline.store(0, Ordering::Release);
            return true;
        }
    }
    false
}

fn retain_gp100_baseline_for_identity(
    id: PciIdentity,
    dsn: u64,
    boot0: u32,
    baseline: u32,
) -> bool {
    if baseline == 0 {
        return true;
    }
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            let _ =
                slot.baseline
                    .compare_exchange(0, baseline, Ordering::AcqRel, Ordering::Acquire);
            return true;
        }
    }
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.dsn.store(dsn, Ordering::Release);
            slot.boot0.store(boot0, Ordering::Release);
            slot.baseline.store(baseline, Ordering::Release);
            return true;
        }
    }
    false
}

/// Imports a retained GP100 baseline ONLY when the newly probed device presents a non-zero
/// PCIe Device Serial Number (DSN) matching the retained record and the same `PMC_BOOT_0`.
/// If the driver cannot establish that the card is the same physical device (absent or
/// mismatched DSN, or different silicon), the stale record is rejected and never applied to
/// a replacement GPU.
fn load_retained_gp100_baseline_verified(id: PciIdentity, dsn: u64, boot0: u32) -> u32 {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            let stored_dsn = slot.dsn.load(Ordering::Acquire);
            let stored_boot0 = slot.boot0.load(Ordering::Acquire);
            if dsn != 0 && stored_dsn == dsn && stored_boot0 == boot0 {
                return slot.baseline.load(Ordering::Acquire);
            }
            // Cannot verify this card is the same physical device (different card or no DSN):
            // reject and retire the stale BDF record so it is never written to a replacement card.
            slot.baseline.store(0, Ordering::Release);
            slot.dsn.store(0, Ordering::Release);
            slot.boot0.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return 0;
        }
    }
    0
}

fn clear_retained_gp100_baseline(id: PciIdentity) {
    let key = gp100_bdf_key(id);
    for slot in RETAINED_GP100_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.baseline.store(0, Ordering::Release);
            slot.dsn.store(0, Ordering::Release);
            slot.boot0.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return;
        }
    }
}

/// Retries restoring any retained GP100 HBMPLL stock baseline during device teardown
/// while the PCI operation mutex is held and BAR0 is still mapped.
/// Returns `0` when no restore was pending or restore succeeded, or `-5` (`-EIO`) when
/// restore failed (in which case the stock coefficient is persisted in `RETAINED_GP100_BASELINES`
/// so it outlives `KernelGpu` storage across removal/re-probe).
/// # Safety
/// `storage` is a live `KernelGpu` whose owner holds the serialized operation lock
/// before `nv_rs_pci_mark_removed` tears down register access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_retry_gp100_hbm_restore(storage: *mut KernelGpu) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let baseline = (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).load(Ordering::Acquire);
        if baseline == 0 {
            return 0;
        }
        let mut io = DirectPciRegIo((*storage).pci.as_ptr());
        if nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
            &mut io,
            &nv_rs_core::gpu::hbm_clock::PROFILE_GP100,
            nv_rs_core::gpu::hbm_clock::HbmCoeff(baseline),
            |us| nv_rs_os_busy_us(us),
        ) {
            (&*ptr::addr_of!((*storage).gp100_hbm_baseline)).store(0, Ordering::Release);
            if let Some(id) = (*storage).pci_identity {
                clear_retained_gp100_baseline(id);
            }
            0
        } else {
            if let Some(id) = (*storage).pci_identity {
                let dsn = nv_rs_pci_dsn((*storage).pci.as_ptr());
                let _ =
                    retain_gp100_baseline_for_identity(id, dsn, (*storage).boot.boot0, baseline);
            }
            -5
        }
    }
}

/// Begin S3 (`action = 1`, Standby) or S4 (`action = 0`, Hibernate) suspend.
/// Returns `1` when caller must perform hardware/modeset suspend, `0` when
/// already suspended (nested refcount incremented), or negative errno.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_suspend_begin(
    storage: *mut KernelGpu,
    action: u32,
    runtime_was_active: bool,
    out_gpu_id: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let Some(pm_action) = PmAction::from_u32(action) else {
            return -22;
        };
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        if !out_gpu_id.is_null() {
            let gpu_id = (*storage).pci_identity.map_or(0, PciIdentity::gpu_id);
            ptr::write(out_gpu_id, gpu_id);
        }
        match (&*ptr::addr_of!((*storage).pm)).begin_suspend(pm_action, runtime_was_active) {
            Ok(SuspendDecision::Nested) => 0,
            Ok(SuspendDecision::Perform) => 1,
            Err(errno) => errno,
        }
    }
}

/// Roll back a failed suspend transition.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_suspend_rollback(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).rollback_suspend();
    }
}

/// Begin S3/S4 resume. Returns `1` when caller must restore PCI/hardware and
/// call `nv_rs_gpu_pm_resume_finish`, `0` for no-op / nested remaining, or `< 0`.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_resume_begin(
    storage: *mut KernelGpu,
    out_flags: *mut u32,
    out_gpu_id: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        if !out_gpu_id.is_null() {
            let gpu_id = (*storage).pci_identity.map_or(0, PciIdentity::gpu_id);
            ptr::write(out_gpu_id, gpu_id);
        }
        match (&*ptr::addr_of!((*storage).pm)).begin_resume() {
            ResumeDecision::AlreadyRunning | ResumeDecision::NestedRemaining => {
                if !out_flags.is_null() {
                    ptr::write(out_flags, 0);
                }
                0
            }
            ResumeDecision::Perform {
                from_hibernate,
                restart_runtime,
            } => {
                if !out_flags.is_null() {
                    let mut flags = 0u32;
                    if from_hibernate {
                        flags |= PM_RESUME_FLAG_FROM_HIBERNATE;
                    }
                    if restart_runtime {
                        flags |= PM_RESUME_FLAG_RESTART_RUNTIME;
                    }
                    ptr::write(out_flags, flags);
                }
                1
            }
        }
    }
}

/// Complete S3/S4 resume after hardware & runtime engines are back online.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_resume_finish(storage: *mut KernelGpu) {
    unsafe {
        if !valid(storage) {
            return;
        }
        (&*ptr::addr_of!((*storage).pm)).finish_resume();
    }
}

/// RTD3 dynamic runtime suspend (`nv_pmops_runtime_suspend` -> `rm_transition_dynamic_power`).
/// Returns `1` to perform D3hot transition, `0` for no-op, `-11` (`-EAGAIN`) if
/// active leases hold the GPU, or negative errno.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_suspend(
    storage: *mut KernelGpu,
    runtime_was_active: bool,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        let refs = state & REFERENCES;
        let pm = &*ptr::addr_of!((*storage).pm);
        let _ = pm.evaluate_rtd3_policy(0, refs);
        match pm.runtime_suspend(refs, runtime_was_active) {
            Ok(RuntimeSuspendDecision::Noop) => 0,
            Ok(RuntimeSuspendDecision::Perform) => 1,
            Err(errno) => errno,
        }
    }
}

/// RTD3 dynamic runtime resume (`nv_pmops_runtime_resume`).
/// Returns `1` when caller must restore D0 and restart runtime engines if
/// `out_flags & PM_RESUME_FLAG_RESTART_RUNTIME`, `0` for no-op, or `< 0`.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_runtime_resume(
    storage: *mut KernelGpu,
    out_flags: *mut u32,
) -> i32 {
    unsafe {
        if !valid(storage) {
            return -22;
        }
        let state = (&*ptr::addr_of!((*storage).lifetime)).load(Ordering::Acquire);
        if state & (REMOVED | CLOSED) != 0 {
            return -19;
        }
        match (&*ptr::addr_of!((*storage).pm)).runtime_resume() {
            RuntimeResumeDecision::Noop => {
                if !out_flags.is_null() {
                    ptr::write(out_flags, 0);
                }
                0
            }
            RuntimeResumeDecision::Perform { restart_runtime } => {
                if !out_flags.is_null() {
                    let flags = if restart_runtime {
                        PM_RESUME_FLAG_RESTART_RUNTIME
                    } else {
                        0
                    };
                    ptr::write(out_flags, flags);
                }
                1
            }
        }
    }
}

/// Query whether the GPU is currently in system S3/S4 suspend.
/// # Safety
/// `storage` is a live `KernelGpu` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_is_suspended(storage: *const KernelGpu) -> bool {
    unsafe {
        if !valid(storage) {
            return false;
        }
        (&*ptr::addr_of!((*storage).pm)).is_suspended()
    }
}

const _: () = assert!(mem::size_of::<ProbeInfo>() == 20);

#[cfg(test)]
mod pm_tests {
    use super::*;

    #[test]
    fn s3_standby_resume_and_nested_count() {
        let pm = PmState::new();
        assert!(!pm.is_suspended());
        assert_eq!(pm.begin_resume(), ResumeDecision::AlreadyRunning);
        assert_eq!(pm.begin_suspend(PmAction::Resume, false), Err(-22));

        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        assert!(pm.is_suspended());
        assert_eq!(pm.suspend_count(), 0);

        // Nested suspend increments suspend_count without repeating hardware teardown.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Nested)
        );
        assert_eq!(pm.suspend_count(), 1);

        // First resume decrements nested depth and stays suspended.
        assert_eq!(pm.begin_resume(), ResumeDecision::NestedRemaining);
        assert!(pm.is_suspended());
        assert_eq!(pm.suspend_count(), 0);

        // Final resume performs hardware restore with saved runtime flag.
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn s4_hibernate_restore_and_rollback() {
        let pm = PmState::new();
        assert_eq!(
            pm.begin_suspend(PmAction::Hibernate, false),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: true,
                restart_runtime: false,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert_eq!(pm.transitions(), 1);

        // Rollback clears suspended state cleanly.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, true),
            Ok(SuspendDecision::Perform)
        );
        pm.rollback_suspend();
        assert!(!pm.is_suspended());
        assert_eq!(pm.begin_resume(), ResumeDecision::AlreadyRunning);
    }

    #[test]
    fn rtd3_runtime_suspend_busy_eagain_and_resume() {
        let pm = PmState::new();
        // Active lease (refs > 1) returns -EAGAIN (-11), matching rm_transition_dynamic_power bTryAgain.
        assert_eq!(pm.runtime_suspend(2, true), Err(-11));
        assert!(!pm.is_runtime_suspended());

        // Idle (refs == 1) enters runtime suspend.
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert!(pm.is_runtime_suspended());
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Noop)
        );

        // Runtime resume returns saved runtime_engines state.
        assert_eq!(
            pm.runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: true
            }
        );
        assert!(!pm.is_runtime_suspended());
        assert_eq!(pm.runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(pm.transitions(), 1);
    }

    #[test]
    fn system_suspend_overrides_rtd3_runtime_suspend() {
        let pm = PmState::new();
        assert_eq!(
            pm.runtime_suspend(1, true),
            Ok(RuntimeSuspendDecision::Perform)
        );
        // Entering S3 while runtime-suspended preserves saved runtime_engines flag.
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Perform)
        );
        // While system-suspended, runtime PM is a no-op (matches rm_transition_dynamic_power flag check).
        assert_eq!(
            pm.runtime_suspend(1, false),
            Ok(RuntimeSuspendDecision::Noop)
        );
        assert_eq!(pm.runtime_resume(), RuntimeResumeDecision::Noop);
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: true,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());
        assert!(!pm.is_runtime_suspended());
    }

    #[test]
    fn idle_gpu_suspend_resume_does_not_spuriously_boot_runtime() {
        let pm = PmState::new();
        // Laptop dGPU never opened before S3/s2idle (`runtime_was_active = false`).
        assert_eq!(
            pm.begin_suspend(PmAction::Standby, false),
            Ok(SuspendDecision::Perform)
        );
        assert_eq!(
            pm.begin_resume(),
            ResumeDecision::Perform {
                from_hibernate: false,
                restart_runtime: false,
            }
        );
        pm.finish_resume();
        assert!(!pm.is_suspended());

        // Same for RTD3 when dGPU runtime was never started.
        assert_eq!(
            pm.runtime_suspend(1, false),
            Ok(RuntimeSuspendDecision::Perform)
        );
        assert_eq!(
            pm.runtime_resume(),
            RuntimeResumeDecision::Perform {
                restart_runtime: false,
            }
        );
        assert!(!pm.is_runtime_suspended());
    }

    #[test]
    fn repeated_active_s3_cycles_preserve_restart_runtime() {
        let pm = PmState::new();
        for cycle in 1u32..=4 {
            assert_eq!(
                pm.begin_suspend(PmAction::Standby, true),
                Ok(SuspendDecision::Perform)
            );
            assert!(pm.is_suspended());
            assert_eq!(
                pm.begin_resume(),
                ResumeDecision::Perform {
                    from_hibernate: false,
                    restart_runtime: true,
                }
            );
            pm.finish_resume();
            assert!(!pm.is_suspended());
            assert_eq!(pm.transitions(), cycle);
        }
    }
}
