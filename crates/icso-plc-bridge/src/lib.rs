// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-plc-bridge`: On-Premise / Offline Closed-Loop PLC-to-Edge-AI Bridge.
//!
//! Status Matrix:
//! - `[IMPLEMENTED]` Deterministic offline/on-premise closed-loop simulator (`PlcStreamSimulator`,
//!   `EdgeAiClosedLoopBridge`) coupled to `icso-op` 5-stage operator & `RankEProcess` guard.
//! - `[WIP]` Wire-level binary/TCP frame codecs (`ModbusTcpCodec`, `ProfinetFrameCodec`, `OpcUaPayloadStub`).
//! - `[PLANNED]` Live hardware socket drivers & vendor SDK FFI adapters
//!   (Siemens SIMATIC Industrial Edge Databus, Rockwell FactoryTalk AI CIP, Schneider EcoStruxure Edge).

#![no_std]
#![forbid(unsafe_code)]

use icso_core::{DeterministicRng, IcsoConfig, IcsoError, RingBuffer};
use icso_op::{IcsoPipeline5Stage, SheafEdge};
use icso_stats::sequential_rank_e_value;

/// Supported Industrial Edge AI deployment targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlcVendorTarget {
    SiemensSimaticEdge,
    RockwellFactoryTalkAi,
    SchneiderEcoStruxureEdge,
}

/// Supported industrial fieldbus / telemetry protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlcProtocol {
    Profinet,
    EtherNetIp,
    ModbusTcp,
    OpcUa,
}

/// Feature readiness tag aligned with Master Specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImplementationStatus {
    Implemented,
    Wip,
    Planned,
}

/// Single deterministic PLC telemetry frame (fixed-size 8-channel stack payload).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlcFrame {
    pub seq_id: u64,
    pub timestamp_ms: u64,
    pub protocol: PlcProtocol,
    pub channels: [f32; 8],
}

/// Closed-loop actuation & safety decision emitted back to PLC / Edge AI agent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedLoopDecision {
    pub seq_id: u64,
    pub target: PlcVendorTarget,
    pub setpoints: [f32; 8],
    pub e_wealth: f64,
    pub safe_fallback_active: bool,
    pub conserved_sum: f32,
}

/// `[IMPLEMENTED]` On-premise / offline closed-loop bridge wrapping `IcsoPipeline5Stage`.
pub struct EdgeAiClosedLoopBridge {
    pub target: PlcVendorTarget,
    pub protocol: PlcProtocol,
    pipeline: IcsoPipeline5Stage,
    score_history: RingBuffer<f32, 32>,
    edges: [SheafEdge; 7],
    d_diag: [f32; 8],
}

impl EdgeAiClosedLoopBridge {
    pub fn new(
        target: PlcVendorTarget,
        protocol: PlcProtocol,
        config: IcsoConfig,
    ) -> Result<Self, IcsoError> {
        let pipeline = IcsoPipeline5Stage::new(config)?;
        let mut edges = [SheafEdge {
            u: 0,
            v: 1,
            weight: 0.25,
        }; 7];
        for (i, e) in edges.iter_mut().enumerate() {
            e.u = i;
            e.v = i + 1;
        }
        Ok(Self {
            target,
            protocol,
            pipeline,
            score_history: RingBuffer::new(0.0),
            edges,
            d_diag: [1.0; 8],
        })
    }

    /// Process one incoming PLC frame and emit a conserved closed-loop setpoint.
    pub fn process_frame(&mut self, frame: &PlcFrame) -> Result<ClosedLoopDecision, IcsoError> {
        let mut out_state = [0.0_f32; 8];
        let mut scratch = [0.0_f32; 16];

        // Compute L2 deviation score against rolling history for conformal rank u_t
        let mut l2 = 0.0_f32;
        for &c in &frame.channels {
            l2 += c * c;
        }
        let score = libm::sqrtf(l2 / 8.0);
        let rank_u = if self.score_history.len() >= 4 {
            let mut hist = [0.0_f32; 32];
            let len = self.score_history.copy_chronological(&mut hist)?;
            let ev = sequential_rank_e_value(&hist[..len], score, 0.75)?;
            // Recover normalized u in [0, 1] from e-value = 1 + 0.75*(u - 0.5)
            (((ev - 1.0) / 0.75) + 0.5).clamp(0.0, 1.0) as f32
        } else {
            0.5
        };
        self.score_history.push(score);

        let res = self.pipeline.step(
            &frame.channels,
            &self.edges,
            &self.d_diag,
            rank_u,
            &mut out_state,
            &mut scratch,
        )?;

        Ok(ClosedLoopDecision {
            seq_id: frame.seq_id,
            target: self.target,
            setpoints: out_state,
            e_wealth: res.e_wealth,
            safe_fallback_active: res.alarm_triggered,
            conserved_sum: res.conserved_sum,
        })
    }
}

/// `[IMPLEMENTED]` Deterministic offline PLC stream generator (`SEED = 42`).
pub struct PlcStreamSimulator {
    rng: DeterministicRng,
    protocol: PlcProtocol,
    seq: u64,
}

impl PlcStreamSimulator {
    pub fn new(protocol: PlcProtocol, seed: u64) -> Self {
        Self {
            rng: DeterministicRng::new(seed),
            protocol,
            seq: 0,
        }
    }

    pub fn next_frame(&mut self, inject_fault_bias: f32) -> PlcFrame {
        let mut channels = [0.0_f32; 8];
        for c in &mut channels {
            *c = 0.5 + 0.05 * (self.rng.next_f32() - 0.5) + inject_fault_bias;
        }
        let frame = PlcFrame {
            seq_id: self.seq,
            timestamp_ms: self.seq * 10,
            protocol: self.protocol,
            channels,
        };
        self.seq += 1;
        frame
    }
}

/// `[WIP]` Zero-Copy `#![no_std]`-friendly Modbus TCP ADU codec (MBAP + FC 0x10 Write Multiple Registers).
pub struct ModbusTcpCodec;

impl ModbusTcpCodec {
    pub const STATUS: ImplementationStatus = ImplementationStatus::Wip;
    pub const MBAP_LEN: usize = 7;
    pub const FRAME_LEN: usize = 7 + 6 + 32; // MBAP(7) + FC10 header(6) + 8*f32(32) = 45 bytes

    /// Encode 8 `f32` channels into big-endian Modbus holding-register payload (32 bytes).
    pub fn encode_registers_stub(channels: &[f32; 8], out_bytes: &mut [u8; 32]) {
        for (i, &val) in channels.iter().enumerate() {
            let be = val.to_be_bytes();
            out_bytes[i * 4..i * 4 + 4].copy_from_slice(&be);
        }
    }

    /// Encode a complete 45-byte Modbus TCP FC `0x10` ADU frame into caller buffer `[u8; 45]`.
    pub fn encode_mbap_write_registers(
        transaction_id: u16,
        unit_id: u8,
        start_addr: u16,
        channels: &[f32; 8],
        out_adu: &mut [u8; Self::FRAME_LEN],
    ) {
        let pdu_len: u16 = 1 + 6 + 32; // UnitId(1) + FC10(6) + data(32)
        out_adu[0..2].copy_from_slice(&transaction_id.to_be_bytes());
        out_adu[2..4].copy_from_slice(&0u16.to_be_bytes()); // Protocol ID = 0
        out_adu[4..6].copy_from_slice(&pdu_len.to_be_bytes());
        out_adu[6] = unit_id;
        out_adu[7] = 0x10; // Write Multiple Registers
        out_adu[8..10].copy_from_slice(&start_addr.to_be_bytes());
        out_adu[10..12].copy_from_slice(&16u16.to_be_bytes()); // 16 x 16-bit registers = 8 x f32
        out_adu[12] = 32; // byte count
        for (i, &val) in channels.iter().enumerate() {
            let off = 13 + i * 4;
            out_adu[off..off + 4].copy_from_slice(&val.to_be_bytes());
        }
    }

    /// Decode and validate a 45-byte Modbus TCP FC `0x10` ADU frame into `(transaction_id, unit_id, channels)`.
    pub fn decode_mbap_write_registers(adu: &[u8]) -> Result<(u16, u8, [f32; 8]), IcsoError> {
        if adu.len() < Self::FRAME_LEN {
            return Err(IcsoError::BufferTooSmall);
        }
        let proto_id = u16::from_be_bytes([adu[2], adu[3]]);
        if proto_id != 0 || adu[7] != 0x10 || adu[12] != 32 {
            return Err(IcsoError::InvalidConfig);
        }
        let tx_id = u16::from_be_bytes([adu[0], adu[1]]);
        let unit_id = adu[6];
        let mut channels = [0.0_f32; 8];
        for (i, ch) in channels.iter_mut().enumerate() {
            let off = 13 + i * 4;
            let v = f32::from_be_bytes([adu[off], adu[off + 1], adu[off + 2], adu[off + 3]]);
            if !v.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
            *ch = v;
        }
        Ok((tx_id, unit_id, channels))
    }
}

/// `[WIP]` Zero-Copy `#![no_std]`-friendly PROFINET RT cyclic frame codec (40 bytes).
pub struct ProfinetFrameCodec;

impl ProfinetFrameCodec {
    pub const STATUS: ImplementationStatus = ImplementationStatus::Wip;
    pub const FRAME_LEN: usize = 2 + 32 + 4; // FrameID(2) + 8*f32(32) + Cycle/Status(4) = 38 bytes

    /// Encode PROFINET RT cyclic frame (`frame_id` in `0x8000..=0xBBFF`).
    pub fn encode_rt_frame(
        frame_id: u16,
        cycle_counter: u16,
        data_status: u8,
        transfer_status: u8,
        channels: &[f32; 8],
        out: &mut [u8; Self::FRAME_LEN],
    ) -> Result<(), IcsoError> {
        if !(0x8000..=0xBBFF).contains(&frame_id) {
            return Err(IcsoError::InvalidConfig);
        }
        out[0..2].copy_from_slice(&frame_id.to_be_bytes());
        for (i, &val) in channels.iter().enumerate() {
            let off = 2 + i * 4;
            out[off..off + 4].copy_from_slice(&val.to_be_bytes());
        }
        out[34..36].copy_from_slice(&cycle_counter.to_be_bytes());
        out[36] = data_status;
        out[37] = transfer_status;
        Ok(())
    }

    /// Decode PROFINET RT cyclic frame into `(frame_id, cycle_counter, data_status, channels)`.
    pub fn decode_rt_frame(frame: &[u8]) -> Result<(u16, u16, u8, [f32; 8]), IcsoError> {
        if frame.len() < Self::FRAME_LEN {
            return Err(IcsoError::BufferTooSmall);
        }
        let frame_id = u16::from_be_bytes([frame[0], frame[1]]);
        if !(0x8000..=0xBBFF).contains(&frame_id) {
            return Err(IcsoError::InvalidConfig);
        }
        let mut channels = [0.0_f32; 8];
        for (i, ch) in channels.iter_mut().enumerate() {
            let off = 2 + i * 4;
            let v =
                f32::from_be_bytes([frame[off], frame[off + 1], frame[off + 2], frame[off + 3]]);
            if !v.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
            *ch = v;
        }
        let cycle_counter = u16::from_be_bytes([frame[34], frame[35]]);
        let data_status = frame[36];
        Ok((frame_id, cycle_counter, data_status, channels))
    }
}

/// `[PLANNED]` Configuration for on-premise / offline closed-loop vendor hardware driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VendorBridgeConfig {
    pub target: PlcVendorTarget,
    pub protocol: PlcProtocol,
    pub cycle_ms: u16,
    pub offline_closed_loop: bool,
}

/// `[PLANNED]` Live vendor hardware driver descriptor & adapter stub.
pub struct VendorHardwareDriver;

impl VendorHardwareDriver {
    pub const STATUS: ImplementationStatus = ImplementationStatus::Planned;

    pub const fn describe(target: PlcVendorTarget) -> &'static str {
        match target {
            PlcVendorTarget::SiemensSimaticEdge => {
                "[PLANNED] Siemens SIMATIC Industrial Edge Databus gRPC/MQTT live connector"
            }
            PlcVendorTarget::RockwellFactoryTalkAi => {
                "[PLANNED] Rockwell FactoryTalk AI EtherNet/IP CIP live scanner"
            }
            PlcVendorTarget::SchneiderEcoStruxureEdge => {
                "[PLANNED] Schneider EcoStruxure Edge AI OPC UA PubSub live adapter"
            }
        }
    }

    pub const fn default_protocol(target: PlcVendorTarget) -> PlcProtocol {
        match target {
            PlcVendorTarget::SiemensSimaticEdge => PlcProtocol::Profinet,
            PlcVendorTarget::RockwellFactoryTalkAi => PlcProtocol::EtherNetIp,
            PlcVendorTarget::SchneiderEcoStruxureEdge => PlcProtocol::OpcUa,
        }
    }

    pub fn validate_plan(cfg: &VendorBridgeConfig) -> Result<(), IcsoError> {
        if cfg.cycle_ms == 0 || !cfg.offline_closed_loop {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icso_core::DEFAULT_SEED;

    #[test]
    fn offline_closed_loop_detects_injected_fault_and_conserves_setpoints() {
        let cfg = IcsoConfig::default();
        let mut sim = PlcStreamSimulator::new(PlcProtocol::Profinet, DEFAULT_SEED);
        let mut bridge = EdgeAiClosedLoopBridge::new(
            PlcVendorTarget::SiemensSimaticEdge,
            PlcProtocol::Profinet,
            cfg,
        )
        .unwrap();

        // 20 nominal frames
        for _ in 0..20 {
            let f = sim.next_frame(0.0);
            let dec = bridge.process_frame(&f).unwrap();
            assert!((dec.conserved_sum - 1.0).abs() < 1e-4);
            assert!(!dec.safe_fallback_active);
        }

        // Inject persistent fault shift until Rank e-Process triggers safe fallback
        let mut triggered = false;
        for _ in 0..30 {
            let f = sim.next_frame(5.0);
            let dec = bridge.process_frame(&f).unwrap();
            assert!((dec.conserved_sum - 1.0).abs() < 1e-4);
            if dec.safe_fallback_active {
                triggered = true;
                break;
            }
        }
        assert!(
            triggered,
            "Rank e-Process guard should trigger on fault shift"
        );
    }

    #[test]
    fn modbus_and_profinet_wip_roundtrip() {
        let channels = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let mut adu = [0u8; ModbusTcpCodec::FRAME_LEN];
        ModbusTcpCodec::encode_mbap_write_registers(7, 1, 100, &channels, &mut adu);
        let (tx, unit, dec_ch) = ModbusTcpCodec::decode_mbap_write_registers(&adu).unwrap();
        assert_eq!((tx, unit), (7, 1));
        assert_eq!(dec_ch, channels);

        let mut pn = [0u8; ProfinetFrameCodec::FRAME_LEN];
        ProfinetFrameCodec::encode_rt_frame(0x8001, 42, 0x35, 0x00, &channels, &mut pn).unwrap();
        let (fid, cyc, st, pn_ch) = ProfinetFrameCodec::decode_rt_frame(&pn).unwrap();
        assert_eq!((fid, cyc, st), (0x8001, 42, 0x35));
        assert_eq!(pn_ch, channels);

        assert_eq!(ModbusTcpCodec::STATUS, ImplementationStatus::Wip);
        assert_eq!(ProfinetFrameCodec::STATUS, ImplementationStatus::Wip);
        assert_eq!(VendorHardwareDriver::STATUS, ImplementationStatus::Planned);
        assert!(
            VendorHardwareDriver::describe(PlcVendorTarget::RockwellFactoryTalkAi)
                .contains("[PLANNED]")
        );
    }

    #[test]
    fn modbus_and_profinet_boundary_and_error_cases() {
        // 1. Buffer too small
        assert_eq!(
            ModbusTcpCodec::decode_mbap_write_registers(&[0u8; 10]),
            Err(IcsoError::BufferTooSmall)
        );
        assert_eq!(
            ProfinetFrameCodec::decode_rt_frame(&[0u8; 10]),
            Err(IcsoError::BufferTooSmall)
        );

        // 2. Invalid Modbus protocol ID / FC / byte count
        let mut bad_adu = [0u8; ModbusTcpCodec::FRAME_LEN];
        ModbusTcpCodec::encode_mbap_write_registers(1, 1, 0, &[1.0; 8], &mut bad_adu);
        bad_adu[2] = 1; // proto_id != 0
        assert_eq!(
            ModbusTcpCodec::decode_mbap_write_registers(&bad_adu),
            Err(IcsoError::InvalidConfig)
        );
        bad_adu[2] = 0;
        bad_adu[7] = 0x03; // wrong FC
        assert_eq!(
            ModbusTcpCodec::decode_mbap_write_registers(&bad_adu),
            Err(IcsoError::InvalidConfig)
        );

        // 3. NaN / Inf payload rejection
        let mut nan_channels = [1.0_f32; 8];
        nan_channels[3] = f32::NAN;
        ModbusTcpCodec::encode_mbap_write_registers(2, 1, 0, &nan_channels, &mut bad_adu);
        assert_eq!(
            ModbusTcpCodec::decode_mbap_write_registers(&bad_adu),
            Err(IcsoError::NumericalInstability)
        );

        let mut pn = [0u8; ProfinetFrameCodec::FRAME_LEN];
        nan_channels[3] = f32::INFINITY;
        ProfinetFrameCodec::encode_rt_frame(0x8000, 0, 0, 0, &nan_channels, &mut pn).unwrap();
        assert_eq!(
            ProfinetFrameCodec::decode_rt_frame(&pn),
            Err(IcsoError::NumericalInstability)
        );

        // 4. Out-of-range PROFINET FrameID (< 0x8000 or > 0xBBFF) and boundary IDs
        assert_eq!(
            ProfinetFrameCodec::encode_rt_frame(0x7FFF, 0, 0, 0, &[0.0; 8], &mut pn),
            Err(IcsoError::InvalidConfig)
        );
        assert_eq!(
            ProfinetFrameCodec::encode_rt_frame(0xBC00, 0, 0, 0, &[0.0; 8], &mut pn),
            Err(IcsoError::InvalidConfig)
        );
        ProfinetFrameCodec::encode_rt_frame(0xBBFF, 65535, 0x35, 0x01, &[0.5; 8], &mut pn).unwrap();
        let (fid, cyc, _, _) = ProfinetFrameCodec::decode_rt_frame(&pn).unwrap();
        assert_eq!((fid, cyc), (0xBBFF, 65535));

        // 5. Decode out-of-range PROFINET FrameID and invalid Modbus byte count
        pn[0] = 0x7F;
        pn[1] = 0xFF;
        assert_eq!(
            ProfinetFrameCodec::decode_rt_frame(&pn),
            Err(IcsoError::InvalidConfig)
        );

        bad_adu[7] = 0x10;
        bad_adu[12] = 16; // invalid byte count != 32
        assert_eq!(
            ModbusTcpCodec::decode_mbap_write_registers(&bad_adu),
            Err(IcsoError::InvalidConfig)
        );
    }

    #[test]
    fn vendor_hardware_driver_planned_config_validation() {
        assert_eq!(
            VendorHardwareDriver::default_protocol(PlcVendorTarget::SiemensSimaticEdge),
            PlcProtocol::Profinet
        );
        assert_eq!(
            VendorHardwareDriver::default_protocol(PlcVendorTarget::RockwellFactoryTalkAi),
            PlcProtocol::EtherNetIp
        );
        assert_eq!(
            VendorHardwareDriver::default_protocol(PlcVendorTarget::SchneiderEcoStruxureEdge),
            PlcProtocol::OpcUa
        );

        let valid = VendorBridgeConfig {
            target: PlcVendorTarget::SiemensSimaticEdge,
            protocol: PlcProtocol::Profinet,
            cycle_ms: 10,
            offline_closed_loop: true,
        };
        assert!(VendorHardwareDriver::validate_plan(&valid).is_ok());

        let zero_cycle = VendorBridgeConfig {
            cycle_ms: 0,
            ..valid
        };
        assert_eq!(
            VendorHardwareDriver::validate_plan(&zero_cycle),
            Err(IcsoError::InvalidConfig)
        );
        let online_only = VendorBridgeConfig {
            offline_closed_loop: false,
            ..valid
        };
        assert_eq!(
            VendorHardwareDriver::validate_plan(&online_only),
            Err(IcsoError::InvalidConfig)
        );
    }
}
