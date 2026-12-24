//! AQL packet encoding and the native AMD queue descriptor.
//!
//! The layouts follow the HSA System Architecture 1.2 packet definitions and
//! the native `amd_queue_t` prefix consumed by CP firmware. The literal
//! expected words in the tests below are taken from the libamdf CTS encoder
//! (`old/repo/hrx-system-main/libamdf/cts/gpu/aql/encoding/packets_test.cc`),
//! so this encoder is pinned to an independent implementation, not to itself.

/// One 64-byte AQL packet as 16 dwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AqlPacket {
    pub words: [u32; 16],
}

// ----- header fields -------------------------------------------------------

/// Packet type for a kernel dispatch.
pub const PACKET_TYPE_KERNEL_DISPATCH: u32 = 2;
/// Packet type for a barrier (AND/OR).
pub const PACKET_TYPE_BARRIER: u32 = 3;

/// Orders this packet after earlier packet completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderBarrier {
    Disabled,
    Enabled,
}

impl HeaderBarrier {
    fn bits(self) -> u32 {
        match self {
            HeaderBarrier::Disabled => 0,
            HeaderBarrier::Enabled => 1 << 8,
        }
    }
}

/// Memory scope of an acquire or release fence in a packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceScope {
    None,
    Agent,
    System,
}

impl FenceScope {
    fn bits(self) -> u32 {
        match self {
            FenceScope::None => 0,
            FenceScope::Agent => 1,
            FenceScope::System => 2,
        }
    }
}

/// Acquire/release scopes carried by one packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceScopes {
    pub acquire: FenceScope,
    pub release: FenceScope,
}

impl FenceScopes {
    pub const SYSTEM: Self = Self {
        acquire: FenceScope::System,
        release: FenceScope::System,
    };
    pub const NONE: Self = Self {
        acquire: FenceScope::None,
        release: FenceScope::None,
    };
}

/// Barrier type for AND/OR barrier packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierType {
    And,
    Or,
}

impl BarrierType {
    fn bits(self) -> u32 {
        match self {
            BarrierType::And => 3,
            BarrierType::Or => 5,
        }
    }
}

/// Dispatch extents. Inactive axes are one in both arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchGeometry {
    /// Number of active dimensions: one, two or three.
    pub dimensions: u16,
    /// Workitems per workgroup along X, Y, Z.
    pub workgroup_size: [u16; 3],
    /// Workitems in the full grid along X, Y, Z (not workgroup counts).
    pub grid_size: [u32; 3],
}

// ----- packet encoders -----------------------------------------------------

impl AqlPacket {
    /// Standard barrier packet with explicit acquire/release scopes.
    ///
    /// A zero dependency address satisfies AND and does not satisfy OR.
    pub fn barrier(
        barrier_type: BarrierType,
        header_barrier: HeaderBarrier,
        completion_signal: u64,
        dependencies: &[u64; 5],
        scopes: FenceScopes,
    ) -> Self {
        let mut words = [0u32; 16];
        words[0] = barrier_type.bits()
            | header_barrier.bits()
            | (scopes.acquire.bits() << 9)
            | (scopes.release.bits() << 11);
        for (i, dependency) in dependencies.iter().enumerate() {
            words[2 + i * 2] = *dependency as u32;
            words[3 + i * 2] = (*dependency >> 32) as u32;
        }
        words[14] = completion_signal as u32;
        words[15] = (completion_signal >> 32) as u32;
        Self { words }
    }

    /// Kernel dispatch packet.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        header_barrier: HeaderBarrier,
        geometry: DispatchGeometry,
        private_segment_bytes: u32,
        group_segment_bytes: u32,
        kernel_descriptor: u64,
        kernarg: u64,
        completion_signal: u64,
        scopes: FenceScopes,
    ) -> Self {
        let mut words = [0u32; 16];
        words[0] = PACKET_TYPE_KERNEL_DISPATCH
            | header_barrier.bits()
            | (scopes.acquire.bits() << 9)
            | (scopes.release.bits() << 11)
            | ((geometry.dimensions as u32) << 16);
        words[1] = geometry.workgroup_size[0] as u32 | ((geometry.workgroup_size[1] as u32) << 16);
        words[2] = geometry.workgroup_size[2] as u32;
        words[3] = geometry.grid_size[0];
        words[4] = geometry.grid_size[1];
        words[5] = geometry.grid_size[2];
        words[6] = private_segment_bytes;
        words[7] = group_segment_bytes;
        words[8] = kernel_descriptor as u32;
        words[9] = (kernel_descriptor >> 32) as u32;
        words[10] = kernarg as u32;
        words[11] = (kernarg >> 32) as u32;
        words[14] = completion_signal as u32;
        words[15] = (completion_signal >> 32) as u32;
        Self { words }
    }
}

// ----- native queue descriptor and signal ----------------------------------

/// The fixed 256-byte prefix of `amd_queue_t` consumed by CP firmware.
///
/// Field offsets are pinned by the tests; they are the native ABI, not an
/// internal layout choice.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct AqlQueueDescriptor {
    pub queue_type: u32,
    pub features: u32,
    pub ring_address: u64,
    pub doorbell_signal: u64,
    pub packet_count: u32,
    pub reserved_queue: u32,
    pub id: u64,
    pub capabilities: u32,
    pub reserved_capabilities: [u32; 3],
    pub write_dispatch_id: u64,
    pub group_segment_aperture_base_hi: u32,
    pub private_segment_aperture_base_hi: u32,
    pub maximum_compute_unit_id: u32,
    pub maximum_wave_id: u32,
    pub reserved_legacy_dispatch_id: u64,
    pub reserved_legacy: [u32; 10],
    pub read_dispatch_id: u64,
    pub read_dispatch_id_byte_offset: u32,
    pub compute_temporary_ring_size: u32,
    pub scratch_resource_descriptor: [u32; 4],
    pub scratch_backing_address: u64,
    pub reserved_scratch_byte_length: u64,
    pub scratch_wave64_lane_byte_length: u32,
    pub queue_properties: u32,
    pub reserved_scratch_frontier: u64,
    pub inactive_signal_address: u64,
    pub reserved_tail: [u32; 14],
}

impl Default for AqlQueueDescriptor {
    fn default() -> Self {
        Self {
            queue_type: 0,
            features: 0,
            ring_address: 0,
            doorbell_signal: 0,
            packet_count: 0,
            reserved_queue: 0,
            id: 0,
            capabilities: 0,
            reserved_capabilities: [0; 3],
            write_dispatch_id: 0,
            group_segment_aperture_base_hi: 0,
            private_segment_aperture_base_hi: 0,
            maximum_compute_unit_id: 0,
            maximum_wave_id: 0,
            reserved_legacy_dispatch_id: 0,
            reserved_legacy: [0; 10],
            read_dispatch_id: 0,
            read_dispatch_id_byte_offset: 0,
            compute_temporary_ring_size: 0,
            scratch_resource_descriptor: [0; 4],
            scratch_backing_address: 0,
            reserved_scratch_byte_length: 0,
            scratch_wave64_lane_byte_length: 0,
            queue_properties: 0,
            reserved_scratch_frontier: 0,
            inactive_signal_address: 0,
            reserved_tail: [0; 14],
        }
    }
}

impl AqlQueueDescriptor {
    /// Byte offset of `read_dispatch_id`, the firmware consumption frontier.
    pub const READ_DISPATCH_ID_BYTE_OFFSET: u32 = 128;
    /// Byte offset of `write_dispatch_id`, the producer reservation frontier.
    pub const WRITE_DISPATCH_ID_BYTE_OFFSET: u32 = 56;

    /// Build the descriptor fields the prototype owns.
    ///
    /// `queue_type` 1 is single producer; `queue_properties` bit 1 selects a
    /// 64-bit doorbell, matching `doorbell_bits = 64`.
    pub fn new(ring_address: u64, control_address: u64, packet_count: u32) -> Self {
        let mut descriptor = Self::default();
        descriptor.queue_type = 1;
        descriptor.features = 1;
        descriptor.ring_address = ring_address;
        descriptor.doorbell_signal = 0;
        descriptor.packet_count = packet_count;
        descriptor.id = control_address;
        descriptor.read_dispatch_id_byte_offset = Self::READ_DISPATCH_ID_BYTE_OFFSET;
        descriptor.queue_properties = 1 << 1;
        descriptor
    }
}

/// The native AMD signal block addressed by AQL packets (64 bytes).
///
/// The command processor atomically decrements `value` on packet completion;
/// the host polls it back to zero.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct AqlSignal {
    pub kind: i64,
    pub value: u64,
    pub event_mailbox_address: u64,
    pub event_id: u32,
    pub reserved_event: u32,
    pub start_timestamp: u64,
    pub end_timestamp: u64,
    pub queue_address: u64,
    pub reserved: u64,
}

impl AqlSignal {
    /// Host-polled USER signal with `initial_value` completions expected.
    pub fn user(initial_value: i64) -> Self {
        Self {
            kind: 1,
            value: initial_value as u64,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn signal_initializes_complete_native_block() {
        let signal = AqlSignal::user(7);
        let words: [u64; 8] = unsafe { std::mem::transmute(signal) };
        assert_eq!(words, [1, 7, 0, 0, 0, 0, 0, 0]);
        assert_eq!(size_of::<AqlSignal>(), 64);
    }

    #[test]
    fn queue_descriptor_prefix_layout() {
        assert_eq!(size_of::<AqlQueueDescriptor>(), 256);
        assert_eq!(offset_of!(AqlQueueDescriptor, ring_address), 8);
        assert_eq!(offset_of!(AqlQueueDescriptor, packet_count), 24);
        assert_eq!(offset_of!(AqlQueueDescriptor, id), 32);
        assert_eq!(offset_of!(AqlQueueDescriptor, write_dispatch_id), 56);
        assert_eq!(
            offset_of!(AqlQueueDescriptor, group_segment_aperture_base_hi),
            64
        );
        assert_eq!(
            offset_of!(AqlQueueDescriptor, private_segment_aperture_base_hi),
            68
        );
        assert_eq!(offset_of!(AqlQueueDescriptor, maximum_compute_unit_id), 72);
        assert_eq!(offset_of!(AqlQueueDescriptor, maximum_wave_id), 76);
        assert_eq!(offset_of!(AqlQueueDescriptor, read_dispatch_id), 128);
        assert_eq!(
            offset_of!(AqlQueueDescriptor, read_dispatch_id_byte_offset),
            136
        );
        assert_eq!(
            offset_of!(AqlQueueDescriptor, compute_temporary_ring_size),
            140
        );
        assert_eq!(
            offset_of!(AqlQueueDescriptor, scratch_resource_descriptor),
            144
        );
        assert_eq!(offset_of!(AqlQueueDescriptor, scratch_backing_address), 160);
        assert_eq!(
            offset_of!(AqlQueueDescriptor, scratch_wave64_lane_byte_length),
            176
        );
        assert_eq!(offset_of!(AqlQueueDescriptor, queue_properties), 180);
        assert_eq!(offset_of!(AqlQueueDescriptor, inactive_signal_address), 192);
    }

    #[test]
    fn barrier_signal_addresses_and_system_scopes() {
        // Reference: AqlEncodingTest.BarrierSignalAddressesAndSystemScopes.
        let packet = AqlPacket::barrier(
            BarrierType::And,
            HeaderBarrier::Enabled,
            0x1234_5678_8765_4300,
            &[0x2345_6789_9876_5400, 0, 0, 0, 0],
            FenceScopes::SYSTEM,
        );
        assert_eq!(
            packet.words,
            [
                0x1503, 0, 0x98765400, 0x23456789, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x87654300,
                0x12345678
            ]
        );
    }

    #[test]
    fn barrier_or_encodes_sparse_dependencies_and_null_completion() {
        // Reference: AqlEncodingTest.BarrierOrEncodesSparseDependenciesAndNullCompletion.
        let packet = AqlPacket::barrier(
            BarrierType::Or,
            HeaderBarrier::Disabled,
            0,
            &[0, 0x1234_5678_8765_4300, 0, 0x2345_6789_9876_5400, 0],
            FenceScopes::SYSTEM,
        );
        assert_eq!(
            packet.words,
            [
                0x1405, 0, 0, 0, 0x87654300, 0x12345678, 0, 0, 0x98765400, 0x23456789, 0, 0, 0, 0,
                0, 0
            ]
        );
    }

    #[test]
    fn barrier_and_allows_null_dependencies_and_completion() {
        // Reference: AqlEncodingTest.BarrierAndAllowsNullDependenciesAndCompletion.
        let packet = AqlPacket::barrier(
            BarrierType::And,
            HeaderBarrier::Enabled,
            0,
            &[0; 5],
            FenceScopes::SYSTEM,
        );
        assert_eq!(
            packet.words,
            [0x1503, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn dispatch_1d_encodes_geometry_resources_and_system_scopes() {
        // Reference: AqlEncodingTest.Dispatch1DEncodesGeometryResourcesAndSystemScopes.
        let packet = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 1,
                workgroup_size: [64, 1, 1],
                grid_size: [1024, 1, 1],
            },
            68,
            128,
            0x1234_5678_8765_4300,
            0x2345_6789_9876_5400,
            0x3456_789a_a987_6500,
            FenceScopes::SYSTEM,
        );
        assert_eq!(
            packet.words,
            [
                0x00011402, 0x00010040, 0x00000001, 0x00000400, 0x00000001, 0x00000001, 0x00000044,
                0x00000080, 0x87654300, 0x12345678, 0x98765400, 0x23456789, 0x00000000, 0x00000000,
                0xa9876500, 0x3456789a
            ]
        );
    }

    #[test]
    fn dispatch_2d_encodes_both_axes_and_inactive_z() {
        // Reference: AqlEncodingTest.Dispatch2DEncodesBothAxesAndInactiveZ.
        let packet = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 2,
                workgroup_size: [16, 4, 1],
                grid_size: [48, 8, 1],
            },
            0,
            0,
            0x1234_5678_8765_4300,
            0x2345_6789_9876_5400,
            0x3456_789a_a987_6500,
            FenceScopes::SYSTEM,
        );
        assert_eq!(
            packet.words,
            [
                0x00021402, 0x00040010, 0x00000001, 0x00000030, 0x00000008, 0x00000001, 0x00000000,
                0x00000000, 0x87654300, 0x12345678, 0x98765400, 0x23456789, 0x00000000, 0x00000000,
                0xa9876500, 0x3456789a
            ]
        );
    }
}
