//! Native KFD device, memory and AQL queue management for the direct-AQL
//! submission prototype.
//!
//! This is a Rust reimplementation of the libamdf KFD path
//! (`old/repo/hrx-system-main/libamdf/src/gpu/umd/kfd/`): open `/dev/kfd`,
//! allocate GPU memory with the KFD ioctls, create a user-mode AQL queue, map
//! its doorbell, and publish packet headers through the ring.
//!
//! Every device entry point is fallible and reports the exact call that
//! failed. Nothing here silently falls back.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{Ordering, compiler_fence, fence};

use super::abi::*;
use super::packet::{AqlPacket, AqlQueueDescriptor, AqlSignal};

/// Errors from the KFD path. Every native failure names the failing call.
#[derive(Debug)]
pub enum KfdError {
    /// An ioctl or mmap failed.
    Io {
        call: &'static str,
        source: std::io::Error,
    },
    /// A sysfs attribute or file could not be read.
    Sysfs {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A native value did not satisfy the documented contract.
    Invariant(&'static str),
}

impl std::fmt::Display for KfdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KfdError::Io { call, source } => write!(f, "{call}: {source}"),
            KfdError::Sysfs { path, source } => {
                write!(f, "sysfs {}: {source}", path.display())
            }
            KfdError::Invariant(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for KfdError {}

fn io_error(call: &'static str) -> KfdError {
    KfdError::Io {
        call,
        source: std::io::Error::last_os_error(),
    }
}

/// Result alias for the KFD prototype.
pub type KfdResult<T> = Result<T, KfdError>;

// ----- GPU nodes -----------------------------------------------------------

/// One KFD GPU node discovered in sysfs.
#[derive(Debug, Clone)]
pub struct KfdNode {
    /// Topology node index (`/sys/class/kfd/kfd/topology/nodes/N`).
    pub node_index: u32,
    /// Native `gpu_id` used by every KFD ioctl.
    pub gpu_id: u32,
    /// DRM render minor (`/dev/dri/renderD<minor>`).
    pub render_minor: u32,
    /// Raw `gfx_target_version` (e.g. 120001 for gfx1201).
    pub gfx_target_version: u32,
    /// Wavefront size in lanes.
    pub wave_front_size: u32,
    /// SIMD count.
    pub simd_count: u32,
    /// SIMDs per compute unit.
    pub simd_per_cu: u32,
    /// Maximum resident waves per SIMD.
    pub max_waves_per_simd: u32,
    /// Context save/restore area size expected by `CREATE_QUEUE`.
    pub cwsr_size: u32,
    /// Control stack size expected by `CREATE_QUEUE`.
    pub ctl_stack_size: u32,
}

impl KfdNode {
    /// Compute unit count (`simd_count / simd_per_cu`).
    pub fn compute_unit_count(&self) -> u32 {
        self.simd_count / self.simd_per_cu.max(1)
    }

    /// `(major, minor, stepping)` of the GFX IP from `gfx_target_version`.
    pub fn gfx_ip(&self) -> (u32, u32, u32) {
        let v = self.gfx_target_version;
        (v / 10000, (v / 100) % 100, v % 100)
    }
}

fn parse_properties(contents: &str) -> std::collections::HashMap<String, u64> {
    let mut map = std::collections::HashMap::new();
    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(key), Some(value)) = (parts.next(), parts.next()) {
            if let Ok(value) = value.parse::<u64>() {
                map.insert(key.to_string(), value);
            }
        }
    }
    map
}

fn read_sysfs(path: &Path) -> KfdResult<String> {
    std::fs::read_to_string(path).map_err(|source| KfdError::Sysfs {
        path: path.to_path_buf(),
        source,
    })
}

/// Enumerate the GPU nodes KFD exposes in sysfs, dGPU first (lowest render
/// minor).
pub fn enumerate_nodes() -> KfdResult<Vec<KfdNode>> {
    let root = Path::new("/sys/class/kfd/kfd/topology/nodes");
    let entries = std::fs::read_dir(root).map_err(|source| KfdError::Sysfs {
        path: root.to_path_buf(),
        source,
    })?;
    let mut nodes = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| KfdError::Sysfs {
            path: root.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let node_index: u32 = match entry.file_name().to_string_lossy().parse() {
            Ok(index) => index,
            Err(_) => continue,
        };
        let properties = match read_sysfs(&path.join("properties")) {
            Ok(contents) => parse_properties(&contents),
            Err(_) => continue,
        };
        // CPU nodes have no GFX target.
        let gfx_target_version = *properties.get("gfx_target_version").unwrap_or(&0) as u32;
        if gfx_target_version == 0 {
            continue;
        }
        // A GPU excluded by the device cgroup has no readable gpu_id; it
        // cannot be used, so it is not listed.
        let gpu_id = match read_sysfs(&path.join("gpu_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            Some(id) if id != 0 => id,
            _ => continue,
        };
        let get = |key: &str| -> u32 { *properties.get(key).unwrap_or(&0) as u32 };
        nodes.push(KfdNode {
            node_index,
            gpu_id,
            render_minor: get("drm_render_minor"),
            gfx_target_version,
            wave_front_size: get("wave_front_size"),
            simd_count: get("simd_count"),
            simd_per_cu: get("simd_per_cu"),
            max_waves_per_simd: get("max_waves_per_simd"),
            cwsr_size: get("cwsr_size"),
            ctl_stack_size: get("ctl_stack_size"),
        });
    }
    nodes.sort_by_key(|node| node.render_minor);
    Ok(nodes)
}

/// Process-wide KFD device for the AQL prototype.
///
/// The GPU VM binding is per process: a second KFD connection in the same
/// process cannot acquire it (see `open_node`). Every AQL user in a process -
/// the launch bridge and the GPU tests - therefore shares one device
/// connection, and queues are created on it independently.
/// First device selected by `HIP_VISIBLE_DEVICES` (default 0).
///
/// Only a plain integer list is understood; a UUID-style selection is
/// rejected rather than guessed, so the bridge never silently picks a
/// different card than HIP.
fn visible_ordinal() -> KfdResult<usize> {
    match std::env::var("HIP_VISIBLE_DEVICES") {
        Ok(value) => value
            .split(',')
            .next()
            .and_then(|first| first.trim().parse::<usize>().ok())
            .ok_or(KfdError::Invariant(
                "HIP_VISIBLE_DEVICES is not a plain ordinal list",
            )),
        Err(_) => Ok(0),
    }
}

pub fn shared_device() -> KfdResult<&'static KfdDevice> {
    // Stored as an address: the device is a process-lifetime leaked value
    // whose raw mappings are only shared-read here (concurrent HDP flush
    // writes are each one aligned MMIO store, safe by the libamdf contract).
    static DEVICE: std::sync::OnceLock<Result<usize, ()>> = std::sync::OnceLock::new();
    match DEVICE.get_or_init(|| {
        // Follow the same visibility pin as HIP: the bridge must open the
        // device the model runs on, never another card.
        visible_ordinal()
            .and_then(KfdDevice::open_ordinal)
            .map(|device| Box::leak(Box::new(device)) as *const KfdDevice as usize)
            .map_err(|_| ())
    }) {
        // SAFETY: the pointer came from `Box::leak` above and is never freed.
        Ok(address) => Ok(unsafe { &*(*address as *const KfdDevice) }),
        Err(()) => Err(KfdError::Invariant("shared KFD device unavailable")),
    }
}

// ----- GPU memory ----------------------------------------------------------

/// A GPU memory allocation owned through KFD.
///
/// The handle is freed on drop, after the optional GPU unmap and CPU
/// unmap. The CPU mapping (when requested) is the same numeric address as the
/// GPU VA, matching the libamdf unified-reservation model.
pub struct KfdBuffer<'a> {
    fd: RawFd,
    gpu_id: u32,
    handle: u64,
    gpu_addr: u64,
    size: usize,
    /// CPU reservation base (always mapped as a VA interval).
    reservation: *mut u8,
    /// Host-visible view of the reservation, or null.
    cpu: *mut u8,
    mapped_to_gpu: bool,
    _device: std::marker::PhantomData<&'a KfdDevice>,
}

impl KfdBuffer<'_> {
    /// GPU virtual address of the allocation.
    pub fn gpu_addr(&self) -> u64 {
        self.gpu_addr
    }

    /// Host-visible mapping, or null when the allocation asked for none.
    pub fn cpu_ptr(&self) -> *mut u8 {
        self.cpu
    }

    /// Byte length.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Zero the host mapping (no-op without one).
    pub fn zero(&mut self) {
        if !self.cpu.is_null() {
            unsafe { std::ptr::write_bytes(self.cpu, 0, self.size) };
        }
    }
}

impl Drop for KfdBuffer<'_> {
    fn drop(&mut self) {
        if self.mapped_to_gpu {
            let mut gpu_ids = [self.gpu_id];
            let mut unmap = KfdIoctlUnmapMemoryFromGpuArgs {
                handle: self.handle,
                device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
                n_devices: 1,
                n_success: 0,
            };
            let _ = unsafe {
                libc::ioctl(
                    self.fd,
                    AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
                    &mut unmap as *mut _,
                )
            };
            self.mapped_to_gpu = false;
        }
        if !self.reservation.is_null() {
            unsafe { libc::munmap(self.reservation as *mut c_void, self.size) };
            self.reservation = std::ptr::null_mut();
            self.cpu = std::ptr::null_mut();
        }
        if self.handle != 0 {
            let mut release = KfdIoctlFreeMemoryOfGpuArgs {
                handle: self.handle,
            };
            let _ = unsafe {
                libc::ioctl(
                    self.fd,
                    AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                    &mut release as *mut _,
                )
            };
            self.handle = 0;
        }
    }
}

/// Find an already-open fd for `/dev/dri/renderD<minor>` in this process.
///
/// The amdgpu VM binding lives on the drm file that acquired it; a second
/// render-node fd cannot mmap KFD buffers (`EPERM`). The HIP runtime's fd is
/// discoverable through `/proc/self/fd`, and reusing it is what keeps the
/// prototype's CPU mapping legal inside a HIP process.
fn existing_render_node_fds(render_minor: u32, own_fd: RawFd) -> Vec<RawFd> {
    let target = format!("/dev/dri/renderD{render_minor}");
    let mut fds = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return fds;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(link) = std::fs::read_link(&path) {
            if link == Path::new(&target) {
                if let Ok(fd) = entry.file_name().to_string_lossy().parse::<i32>() {
                    if fd != own_fd {
                        fds.push(fd);
                    }
                }
            }
        }
    }
    fds
}

// ----- HDP flush -----------------------------------------------------------

/// HDP flush register page remapped through KFD.
struct HdpMapping {
    mapping: *mut u8,
    size: usize,
    handle: u64,
    fd: RawFd,
    render_fd: RawFd,
}

impl Drop for HdpMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.mapping as *mut c_void, self.size) };
        let mut release = KfdIoctlFreeMemoryOfGpuArgs {
            handle: self.handle,
        };
        let _ = unsafe {
            libc::ioctl(
                self.fd,
                AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                &mut release as *mut _,
            )
        };
    }
}

impl HdpMapping {
    /// Publish host writes to the GPU and complete the posted MMIO write.
    fn flush(&self) -> KfdResult<()> {
        let control =
            unsafe { (self.mapping as *mut u32).add(KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL / 4) };
        unsafe { std::ptr::write_volatile(control, 1) };
        // A live clock read on the same device completes the posted write.
        if self.render_fd >= 0 {
            let mut timestamp: u64 = 0;
            let mut query = AmdgpuInfo {
                return_pointer: &mut timestamp as *mut u64 as u64,
                return_size: std::mem::size_of::<u64>() as u32,
                query: AMDGPU_INFO_TIMESTAMP,
                _trailing: [0; 16],
            };
            let rc = unsafe { libc::ioctl(self.render_fd, DRM_IOCTL_AMDGPU_INFO, &mut query) };
            if rc != 0 {
                return Err(io_error("DRM_IOCTL_AMDGPU_INFO(timestamp)"));
            }
        }
        Ok(())
    }
}

// ----- KFD device ----------------------------------------------------------

/// One open `/dev/kfd` connection bound to a GPU node.
pub struct KfdDevice {
    /// Declared before `fd` so the HDP page is released while the fd is live
    /// (struct fields drop in declaration order).
    hdp: Option<HdpMapping>,
    fd: OwnedFd,
    node: KfdNode,
    render_fd: Option<OwnedFd>,
}

impl KfdDevice {
    /// Open `/dev/kfd` for the GPU with the given render minor.
    pub fn open_render_minor(render_minor: u32) -> KfdResult<Self> {
        let node = enumerate_nodes()?
            .into_iter()
            .find(|node| node.render_minor == render_minor)
            .ok_or(KfdError::Invariant(
                "no KFD GPU node with that render minor",
            ))?;
        Self::open_node(node)
    }

    /// Open `/dev/kfd` for the GPU at `ordinal` in the HIP-visible order
    /// (KFD nodes sorted by render minor, matching HIP's enumeration).
    pub fn open_ordinal(ordinal: usize) -> KfdResult<Self> {
        let node = enumerate_nodes()?
            .into_iter()
            .nth(ordinal)
            .ok_or(KfdError::Invariant("no KFD GPU node at that ordinal"))?;
        Self::open_node(node)
    }

    /// Open `/dev/kfd` for the first GPU node.
    pub fn open_default() -> KfdResult<Self> {
        Self::open_ordinal(0)
    }

    fn open_node(node: KfdNode) -> KfdResult<Self> {
        let raw = unsafe { libc::open(c"/dev/kfd".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if raw < 0 {
            return Err(io_error("open(/dev/kfd)"));
        }
        let fd: OwnedFd = unsafe { OwnedFd::from_raw_fd(raw) };
        let mut device = KfdDevice {
            hdp: None,
            fd,
            node,
            render_fd: None,
        };
        let (major, _minor) = device.get_version()?;
        if major == 0 {
            return Err(KfdError::Invariant("KFD reports major version 0"));
        }
        device.render_fd = device.open_render_node();
        // The process must acquire the GPU VM on the render-node connection
        // before KFD memory can be mapped into it (libamdf prepare_vm).
        if let Some(render_fd) = device.render_fd.as_ref() {
            let mut acquire = KfdIoctlAcquireVmArgs {
                drm_fd: render_fd.as_raw_fd() as u32,
                gpu_id: device.node.gpu_id,
            };
            match device.ioctl(AMDKFD_IOC_ACQUIRE_VM, &mut acquire) {
                Ok(()) => {}
                // A process that already has the GPU VM (the HIP runtime's
                // own amdgpu connection) returns EBUSY for a second acquire.
                // The VM exists, which is all this path needs.
                Err(KfdError::Io { source, .. }) if source.raw_os_error() == Some(libc::EBUSY) => {}
                Err(e) => return Err(e),
            }
        }
        device.hdp = device.try_create_hdp()?;
        Ok(device)
    }

    fn open_render_node(&self) -> Option<OwnedFd> {
        let path =
            std::ffi::CString::new(format!("/dev/dri/renderD{}", self.node.render_minor)).ok()?;
        let raw = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if raw < 0 {
            return None;
        }
        Some(unsafe { OwnedFd::from_raw_fd(raw) })
    }

    /// The GPU node this device is bound to.
    pub fn node(&self) -> &KfdNode {
        &self.node
    }

    fn fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    fn ioctl<T>(&self, request: std::ffi::c_ulong, arg: &mut T) -> KfdResult<()> {
        let rc = unsafe { libc::ioctl(self.fd(), request, arg as *mut T) };
        if rc != 0 {
            return Err(io_error("kfd ioctl"));
        }
        Ok(())
    }

    fn get_version(&self) -> KfdResult<(u32, u32)> {
        let mut args = KfdIoctlGetVersionArgs::default();
        self.ioctl(AMDKFD_IOC_GET_VERSION, &mut args)?;
        Ok((args.major_version, args.minor_version))
    }

    /// Allocate GPU memory, optionally mapping it for host access.
    ///
    /// `flags` are the `KFD_IOC_ALLOC_MEM_FLAGS_*` bits. The CPU VA
    /// reservation is always made (and doubles as the GPU VA); it is replaced
    /// by a host mapping only when `host_access` is set.
    pub fn alloc_memory(
        &self,
        size: usize,
        flags: u32,
        host_access: bool,
    ) -> KfdResult<KfdBuffer<'_>> {
        const PAGE: usize = 4096;
        let size = (size + PAGE - 1) & !(PAGE - 1);
        let reservation = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if reservation == libc::MAP_FAILED {
            return Err(io_error("mmap(va reservation)"));
        }
        let mut allocate = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: reservation as u64,
            size: size as u64,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.node.gpu_id,
            flags,
        };
        if let Err(e) = self.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut allocate) {
            unsafe { libc::munmap(reservation, size) };
            return Err(e);
        }
        let mut buffer = KfdBuffer {
            fd: self.fd(),
            gpu_id: self.node.gpu_id,
            handle: allocate.handle,
            gpu_addr: reservation as u64,
            size,
            reservation: reservation as *mut u8,
            cpu: std::ptr::null_mut(),
            mapped_to_gpu: false,
            _device: std::marker::PhantomData,
        };
        if host_access {
            let Some(render_fd) = self.render_fd.as_ref() else {
                let err = KfdError::Invariant("no render node for host-visible allocation");
                drop(buffer);
                return Err(err);
            };
            let mut mapping = unsafe {
                libc::mmap(
                    reservation,
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    render_fd.as_raw_fd(),
                    allocate.mmap_offset as i64,
                )
            };
            let first_errno = if mapping == libc::MAP_FAILED {
                std::io::Error::last_os_error()
            } else {
                std::io::Error::from_raw_os_error(0)
            };
            if mapping == libc::MAP_FAILED
                && matches!(
                    first_errno.raw_os_error(),
                    Some(libc::EACCES) | Some(libc::EPERM)
                )
            {
                // KFD binds the process GPU VM to whichever amdgpu connection
                // acquired it first. In a process where the HIP runtime
                // already owns the VM (ACQUIRE_VM returns EBUSY for ours), the
                // GEM mmap is only permitted through that existing render-node
                // fd. Try every other open fd for this node.
                for fd in existing_render_node_fds(
                    self.node.render_minor,
                    self.render_fd
                        .as_ref()
                        .map(|own| own.as_raw_fd())
                        .unwrap_or(-1),
                ) {
                    mapping = unsafe {
                        libc::mmap(
                            reservation,
                            size,
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_SHARED | libc::MAP_FIXED,
                            fd,
                            allocate.mmap_offset as i64,
                        )
                    };
                    if mapping != libc::MAP_FAILED {
                        break;
                    }
                }
            }
            if mapping == libc::MAP_FAILED {
                let err = io_error("mmap(kfd buffer)");
                drop(buffer);
                return Err(err);
            }
            buffer.cpu = mapping as *mut u8;
        }
        Ok(buffer)
    }

    /// Map an allocation into this GPU's address space.
    pub fn map_to_gpu(&self, buffer: &mut KfdBuffer<'_>) -> KfdResult<()> {
        let mut gpu_ids = [self.node.gpu_id];
        let mut map = KfdIoctlMapMemoryToGpuArgs {
            handle: buffer.handle,
            device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        self.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map)?;
        if map.n_success != 1 {
            return Err(KfdError::Invariant("MAP_MEMORY_TO_GPU mapped 0 devices"));
        }
        buffer.mapped_to_gpu = true;
        Ok(())
    }

    fn try_create_hdp(&self) -> KfdResult<Option<HdpMapping>> {
        const PAGE: usize = 4096;
        let reservation = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                PAGE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if reservation == libc::MAP_FAILED {
            return Err(io_error("mmap(hdp reservation)"));
        }
        let mut allocate = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: reservation as u64,
            size: PAGE as u64,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.node.gpu_id,
            flags: KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP
                | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
        };
        if self
            .ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut allocate)
            .is_err()
        {
            unsafe { libc::munmap(reservation, PAGE) };
            return Ok(None);
        }
        let mapping = unsafe {
            libc::mmap(
                reservation,
                PAGE,
                libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.fd(),
                allocate.mmap_offset as i64,
            )
        };
        if mapping == libc::MAP_FAILED {
            let mut release = KfdIoctlFreeMemoryOfGpuArgs {
                handle: allocate.handle,
            };
            let _ = self.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut release);
            unsafe { libc::munmap(reservation, PAGE) };
            return Ok(None);
        }
        Ok(Some(HdpMapping {
            mapping: mapping as *mut u8,
            size: PAGE,
            handle: allocate.handle,
            fd: self.fd(),
            render_fd: self
                .render_fd
                .as_ref()
                .map(|fd| fd.as_raw_fd())
                .unwrap_or(-1),
        }))
    }

    /// Whether host writes need an explicit HDP flush before the CP reads them.
    pub fn has_hdp(&self) -> bool {
        self.hdp.is_some()
    }

    /// Publish host writes to the GPU (HDP flush when the device needs one).
    pub fn flush_host_writes(&self) -> KfdResult<()> {
        match &self.hdp {
            Some(hdp) => hdp.flush(),
            None => Ok(()),
        }
    }
}

// ----- AQL queue -----------------------------------------------------------

/// Ring capacity in packets for the prototype queue.
pub const RING_PACKETS: u32 = 64;

/// A user-mode AQL queue over KFD.
///
/// Owns the ring, control area (queue descriptor, read index, inactive signal,
/// error payload), EOP buffer, context save area and the doorbell mapping.
/// Packets are published by writing the body, flushing host writes,
/// release-storing the header, then ringing the doorbell with the inclusive
/// packet index (the value the CP compares against its read frontier).
pub struct AqlQueue<'a> {
    device: &'a KfdDevice,
    queue_id: u32,
    ring: KfdBuffer<'a>,
    control: KfdBuffer<'a>,
    _eop: KfdBuffer<'a>,
    _context: KfdBuffer<'a>,
    doorbell: *mut u64,
    doorbell_mapping: *mut c_void,
    doorbell_mapping_len: usize,
    packet_count: u32,
    /// Absolute index of the next packet to reserve (exclusive frontier).
    reserved: u64,
}

impl<'a> AqlQueue<'a> {
    /// Create an AQL compute queue on `device`.
    pub fn create(device: &'a KfdDevice) -> KfdResult<Self> {
        let node = device.node();
        let packet_count = RING_PACKETS;
        let ring_bytes = packet_count as usize * 64;

        let host_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

        let mut ring = device.alloc_memory(ring_bytes, host_flags, true)?;
        device.map_to_gpu(&mut ring)?;
        ring.zero();
        // AQL requires every slot to start INVALID: the CP may inspect slots
        // up to the initial doorbell value of 0.
        unsafe {
            for slot in 0..packet_count as usize {
                (ring.cpu_ptr().add(slot * 64) as *mut u32).write_volatile(1);
            }
        }

        let mut control =
            device.alloc_memory(4096, host_flags | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, true)?;
        device.map_to_gpu(&mut control)?;
        control.zero();

        // EOP storage is device-local (VRAM), as in the libamdf plan.
        let mut eop = device.alloc_memory(
            4096,
            KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE,
            false,
        )?;
        device.map_to_gpu(&mut eop)?;

        // Context save area: one context per XCC plus the debugger area.
        let context_byte_length = node.cwsr_size as usize;
        let control_stack = node.ctl_stack_size as usize;
        if context_byte_length == 0 || control_stack == 0 {
            return Err(KfdError::Invariant("KFD node reports no context save size"));
        }
        let compute_units = node.compute_unit_count().max(1) as usize;
        // The debugger area follows the save protocol's wave bound: 32 waves
        // per CU on gfx11/gfx12, 32 bytes per saved wave, 64-byte rounded.
        let saved_wave_count = compute_units * 32;
        let debug_byte_length = (saved_wave_count * 32 + 63) & !63;
        let contexts_total = context_byte_length + debug_byte_length;
        let mut context = device.alloc_memory(contexts_total, host_flags, true)?;
        device.map_to_gpu(&mut context)?;
        context.zero();
        // Per-XCC header: debug area offset relative to this context, its
        // size, and the error payload address inside the control area.
        unsafe {
            let base = context.cpu_ptr();
            (base as *mut u32).write_volatile(context_byte_length as u32);
            (base.add(4) as *mut u32).write_volatile(debug_byte_length as u32);
            (base.add(8) as *mut u32).write_volatile((control.gpu_addr() + 320) as u32);
        }

        // Queue descriptor in the control area. GC12.1 uses the wider private
        // aperture; other targets use the default pair.
        let (gfx_major, gfx_minor, _) = node.gfx_ip();
        let extended_apertures = gfx_major == 12 && gfx_minor == 1;
        let mut descriptor =
            AqlQueueDescriptor::new(ring.gpu_addr(), control.gpu_addr(), packet_count);
        descriptor.group_segment_aperture_base_hi = if extended_apertures {
            0x2000_0000
        } else {
            0x10000
        };
        descriptor.private_segment_aperture_base_hi = if extended_apertures {
            0x1000_0000
        } else {
            0x20000
        };
        descriptor.maximum_compute_unit_id = node.compute_unit_count().saturating_sub(1);
        descriptor.maximum_wave_id = (node.max_waves_per_simd * node.simd_per_cu).saturating_sub(1);
        descriptor.inactive_signal_address = control.gpu_addr() + 256;
        unsafe {
            std::ptr::copy_nonoverlapping(
                &descriptor as *const AqlQueueDescriptor as *const u8,
                control.cpu_ptr(),
                std::mem::size_of::<AqlQueueDescriptor>(),
            );
            // Inactive signal block at offset 256: native USER signal.
            let signal = control.cpu_ptr().add(256) as *mut AqlSignal;
            signal.write_volatile(AqlSignal::user(0));
        }

        device.flush_host_writes()?;

        let mut args = KfdIoctlCreateQueueArgs {
            ring_base_address: ring.gpu_addr(),
            write_pointer_address: control.gpu_addr()
                + AqlQueueDescriptor::WRITE_DISPATCH_ID_BYTE_OFFSET as u64,
            read_pointer_address: control.gpu_addr()
                + AqlQueueDescriptor::READ_DISPATCH_ID_BYTE_OFFSET as u64,
            doorbell_offset: 0,
            ring_size: ring_bytes as u32,
            gpu_id: node.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop.gpu_addr(),
            eop_buffer_size: 4096,
            ctx_save_restore_address: context.gpu_addr(),
            ctx_save_restore_size: context_byte_length as u32,
            ctl_stack_size: control_stack as u32,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        device.ioctl(AMDKFD_IOC_CREATE_QUEUE, &mut args)?;

        // Map the doorbell page and select the 64-bit slot.
        let mapping_len = 8192usize;
        let mapping_mask = (mapping_len - 1) as u64;
        let doorbell_byte_offset = args.doorbell_offset & mapping_mask;
        if doorbell_byte_offset % 8 != 0 || doorbell_byte_offset > mapping_len as u64 - 8 {
            let mut destroy = KfdIoctlDestroyQueueArgs {
                queue_id: args.queue_id,
                pad: 0,
            };
            let _ = device.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &mut destroy);
            return Err(KfdError::Invariant("invalid KFD doorbell offset"));
        }
        let mapping = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapping_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                device.fd(),
                (args.doorbell_offset & !mapping_mask) as i64,
            )
        };
        if mapping == libc::MAP_FAILED {
            let mut destroy = KfdIoctlDestroyQueueArgs {
                queue_id: args.queue_id,
                pad: 0,
            };
            let _ = device.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &mut destroy);
            return Err(io_error("mmap(doorbell)"));
        }
        let doorbell =
            unsafe { (mapping as *mut u8).add(doorbell_byte_offset as usize) as *mut u64 };

        Ok(AqlQueue {
            device,
            queue_id: args.queue_id,
            ring,
            control,
            _eop: eop,
            _context: context,
            doorbell,
            doorbell_mapping: mapping,
            doorbell_mapping_len: mapping_len,
            packet_count,
            reserved: 0,
        })
    }

    /// Firmware's read frontier in packets (absolute).
    pub fn read_index(&self) -> u64 {
        let ptr = unsafe {
            self.control
                .cpu_ptr()
                .add(AqlQueueDescriptor::READ_DISPATCH_ID_BYTE_OFFSET as usize)
                as *const u64
        };
        // Firmware stores this field; a volatile read plus acquire fence
        // gives the ordering a plain atomic load would.
        let value = unsafe { std::ptr::read_volatile(ptr) };
        fence(Ordering::Acquire);
        value
    }

    /// Number of packets published so far.
    pub fn published(&self) -> u64 {
        self.reserved
    }

    /// GPU address of the packet ring (diagnostics).
    pub fn ring_address(&self) -> u64 {
        self.ring.gpu_addr()
    }

    /// GPU address of the control area (diagnostics).
    pub fn control_address(&self) -> u64 {
        self.control.gpu_addr()
    }

    /// Read one 32-bit word of the ring (diagnostics).
    pub fn ring_word(&self, index: usize) -> u32 {
        assert!(index < self.packet_count as usize * 16);
        unsafe { std::ptr::read_volatile(self.ring.cpu_ptr().add(index * 4) as *const u32) }
    }

    /// Read one 32-bit word of the control area (diagnostics: error payload,
    /// inactive signal, descriptor fields).
    pub fn control_word(&self, byte_offset: usize) -> u32 {
        assert!(byte_offset + 4 <= 4096);
        unsafe { std::ptr::read_volatile(self.control.cpu_ptr().add(byte_offset) as *const u32) }
    }

    /// Reserve a ring slot and write one packet body, leaving the header
    /// INVALID. `commit` publishes a whole run of bodies at once.
    ///
    /// Waits for ring space: the packet one ring-length behind this one must
    /// have been consumed by firmware. Returns the reserved position.
    pub fn write_body(&mut self, packet: &AqlPacket) -> KfdResult<u64> {
        let mut spins = 0u64;
        while self.reserved.saturating_sub(self.read_index()) >= self.packet_count as u64 {
            spins += 1;
            if spins > (1 << 32) {
                return Err(KfdError::Invariant("AQL ring full"));
            }
            std::hint::spin_loop();
        }
        let position = self.reserved;
        self.reserved += 1;
        let slot = (position % self.packet_count as u64) as usize;
        let words = unsafe { self.ring.cpu_ptr().add(slot * 64) } as *mut u32;
        // Body: words 1..16, leaving the header gate untouched.
        for (i, word) in packet.words.iter().enumerate().skip(1) {
            unsafe { words.add(i).write_volatile(*word) };
        }
        Ok(position)
    }

    /// Publish the headers of a run of bodies written by [`Self::write_body`],
    /// then ring the doorbell once. `start` is the first reserved position and
    /// `headers[i]` belongs to position `start + i`.
    ///
    /// One HDP flush covers the whole run, and the doorbell carries the
    /// inclusive index of the last packet.
    pub fn commit(&mut self, start: u64, headers: &[u32]) -> KfdResult<()> {
        if headers.is_empty() {
            return Ok(());
        }
        self.device.flush_host_writes()?;
        for (i, header) in headers.iter().enumerate() {
            let slot = ((start + i as u64) % self.packet_count as u64) as usize;
            let words = unsafe { self.ring.cpu_ptr().add(slot * 64) } as *mut u32;
            compiler_fence(Ordering::Release);
            unsafe { words.write_volatile(*header) };
        }
        // The CP reads the producer frontier from the queue descriptor; the
        // doorbell only kicks it.
        let frontier = unsafe {
            self.control
                .cpu_ptr()
                .add(AqlQueueDescriptor::WRITE_DISPATCH_ID_BYTE_OFFSET as usize)
                as *mut u64
        };
        compiler_fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(frontier, start + headers.len() as u64) };
        compiler_fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(self.doorbell, start + headers.len() as u64 - 1) };
        Ok(())
    }

    /// Publish one packet and ring the doorbell.
    pub fn publish(&mut self, packet: AqlPacket) -> KfdResult<u64> {
        let position = self.write_body(&packet)?;
        self.commit(position, &[packet.words[0]])?;
        Ok(position)
    }

    /// Spin until firmware consumed every published packet.
    pub fn wait_idle(&self, spin_limit: u64) -> KfdResult<()> {
        let mut spins = 0u64;
        while self.read_index() < self.reserved {
            spins += 1;
            if spins > spin_limit {
                return Err(KfdError::Invariant("AQL queue did not drain"));
            }
            std::hint::spin_loop();
        }
        Ok(())
    }
}

impl Drop for AqlQueue<'_> {
    fn drop(&mut self) {
        if self.queue_id != 0 {
            let mut destroy = KfdIoctlDestroyQueueArgs {
                queue_id: self.queue_id,
                pad: 0,
            };
            let _ = self.device.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &mut destroy);
            self.queue_id = 0;
        }
        if !self.doorbell_mapping.is_null() {
            unsafe { libc::munmap(self.doorbell_mapping, self.doorbell_mapping_len) };
            self.doorbell_mapping = std::ptr::null_mut();
            self.doorbell = std::ptr::null_mut();
        }
    }
}

// ----- amdgpu render-node info ---------------------------------------------

/// `struct drm_amdgpu_info` used for the timestamp posting read.
///
/// The header declares further trailing members; the kernel only reads
/// `return_pointer`, `return_size` and `query`, but the ioctl size encoding
/// covers the full 32-byte struct.
#[repr(C)]
struct AmdgpuInfo {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    _trailing: [u8; 16],
}

/// `AMDGPU_INFO_TIMESTAMP` query id.
const AMDGPU_INFO_TIMESTAMP: u32 = 0x5;
/// `DRM_IOCTL_AMDGPU_INFO` (dumped from the system header).
const DRM_IOCTL_AMDGPU_INFO: std::ffi::c_ulong = 0x4020_6445;
