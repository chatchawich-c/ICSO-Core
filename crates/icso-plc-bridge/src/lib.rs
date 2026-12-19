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

use core_wavelet::lifting_int::{overflow_bound, Cdf53Int};
use core_wavelet::LiftingScheme;
use icso_core::{DeterministicRng, IcsoConfig, IcsoError, RingBuffer};
use icso_op::certified_guard::{project_tightened_safe_f32, CertifiedLogEProcess};
use icso_op::fk_thermal_guard::certify_fk_network_margin;
use icso_op::lyapunov_bifurcation::{lyapunov_margin, project_bifurcation_safe_f32};
use icso_op::thermal_budget_ctrl::{pontryagin_shadow_derate, ThermalZohCbfGuard};
use icso_op::{IcsoPipeline5Stage, SheafEdge};
use icso_stats::sequential_rank_e_value;

/// P87 pure-slice Tri-Regime polarity guard (`#![no_std]`, Zero-Heap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriRegimePolarity {
    AlignedPositive,
    AmbiguousSpan,
    AdversarialNegative,
}

/// P87 zero-heap Rayleigh polarity-flip detector on consecutive telemetry frames.
#[inline]
pub fn tri_regime_polarity_check(curr: &[f32], prev: &[f32], lam_max: f32) -> TriRegimePolarity {
    let n = curr.len().min(prev.len());
    if n == 0 || !lam_max.is_finite() {
        return TriRegimePolarity::AmbiguousSpan;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        let a = curr[i] as f64;
        let b = prev[i] as f64;
        if !a.is_finite() || !b.is_finite() {
            return TriRegimePolarity::AdversarialNegative;
        }
        num += a * b;
        den += b * b;
    }
    if den <= 1e-12 {
        return TriRegimePolarity::AmbiguousSpan;
    }
    let q = num / den;
    let tol = 0.05 * libm::fabs(lam_max as f64).max(1e-6);
    if q >= tol {
        TriRegimePolarity::AlignedPositive
    } else if q <= -tol {
        TriRegimePolarity::AdversarialNegative
    } else {
        TriRegimePolarity::AmbiguousSpan
    }
}

/// P88 zero-heap antipodal zero-sum energy floor `sum_i (left[i] + right[i])^2`.
#[inline]
pub fn zero_sum_antipodal_energy(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len());
    let mut e = 0.0_f64;
    for i in 0..n {
        let s = (left[i] as f64) + (right[i] as f64);
        e += s * s;
    }
    e
}

/// P88 dual-ring coincidence TOF / Poisson floor guard (`#![no_std]`, Zero-Heap).
#[derive(Clone, Debug)]
pub struct DualRingCoincidenceGuard<const W: usize> {
    ring_a: RingBuffer<f32, W>,
    ring_b: RingBuffer<f32, W>,
}

impl<const W: usize> Default for DualRingCoincidenceGuard<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const W: usize> DualRingCoincidenceGuard<W> {
    pub const fn new() -> Self {
        Self {
            ring_a: RingBuffer::new(0.0),
            ring_b: RingBuffer::new(0.0),
        }
    }

    pub fn push_pair(&mut self, a: f32, b: f32) {
        self.ring_a.push(a);
        self.ring_b.push(b);
    }

    pub fn mean_antipodal_residual(&self) -> f64 {
        let n = self.ring_a.len().min(self.ring_b.len());
        if n == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for i in 0..n {
            let a = self.ring_a.get_chronological(i).unwrap_or(0.0) as f64;
            let b = self.ring_b.get_chronological(i).unwrap_or(0.0) as f64;
            let s = a + b;
            acc += s * s;
        }
        acc / (n as f64)
    }
}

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

/// Extended closed-loop decision embedding P81, P83, P87, and P88 safety certificates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedClosedLoopDecision {
    pub base: ClosedLoopDecision,
    pub lyapunov_margin_gamma: f64,
    pub log_e_hat: f64,
    pub err_bound: f64,
    pub certified_alarm: bool,
    pub polarity_regime: TriRegimePolarity,
    pub antipodal_energy: f64,
}

/// `[IMPLEMENTED]` On-premise / offline closed-loop bridge wrapping `IcsoPipeline5Stage`.
pub struct EdgeAiClosedLoopBridge {
    pub target: PlcVendorTarget,
    pub protocol: PlcProtocol,
    pipeline: IcsoPipeline5Stage,
    cert_e: CertifiedLogEProcess,
    score_history: RingBuffer<f32, 32>,
    prev_channels: [f32; 8],
    has_prev: bool,
    coincidence_guard: DualRingCoincidenceGuard<16>,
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
        let cert_e = CertifiedLogEProcess::new(config.alpha as f64)?;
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
            cert_e,
            score_history: RingBuffer::new(0.0),
            prev_channels: [0.0; 8],
            has_prev: false,
            coincidence_guard: DualRingCoincidenceGuard::new(),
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

    /// Process one incoming PLC frame with coupled P81 (Lyapunov), P83 (CertifiedLogEProcess),
    /// P87 (polarity tri-regime), and P88 (antipodal coincidence) safety hooks.
    pub fn process_frame_certified(
        &mut self,
        frame: &PlcFrame,
        antipodal_channels: &[f32; 8],
        eps_fp: f32,
    ) -> Result<CertifiedClosedLoopDecision, IcsoError> {
        // P87 polarity check against previous telemetry frame
        let polarity_regime = if self.has_prev {
            tri_regime_polarity_check(&frame.channels, &self.prev_channels, 1.0)
        } else {
            TriRegimePolarity::AlignedPositive
        };
        self.prev_channels = frame.channels;
        self.has_prev = true;

        // P88 zero-sum antipodal conservation energy
        for i in 0..8 {
            self.coincidence_guard
                .push_pair(frame.channels[i], antipodal_channels[i]);
        }
        let antipodal_energy = zero_sum_antipodal_energy(&frame.channels, antipodal_channels);

        let mut base = self.process_frame(frame)?;

        // P81 check on canonical 2D stabilized closed-loop Jacobian A = [[-1.5, 0.2], [-0.2, -1.5]], P = I
        let a_stable = [-1.5_f64, 0.2, -0.2, -1.5];
        let p_id = [1.0_f64, 0.0, 0.0, 1.0];
        let lyap_gamma = lyapunov_margin(&a_stable, &p_id, 2).unwrap_or(0.0);

        // If polarity inversion or high antipodal imbalance occurs, project 2D actuator pair safely (P81)
        let mut rank_u_cert = 0.5_f64;
        if polarity_regime == TriRegimePolarity::AdversarialNegative || antipodal_energy > 0.25 {
            rank_u_cert = 0.99;
            let mut safe2 = [0.0_f32; 2];
            project_bifurcation_safe_f32(
                &[frame.channels[0], frame.channels[1]],
                &[-1.5, 0.2, -0.2, -1.5],
                &[1.0, 0.0, 0.0, 1.0],
                &[base.setpoints[0], base.setpoints[1]],
                0.5,
                eps_fp.max(1e-6),
                &mut safe2,
            )?;
            base.setpoints[0] = safe2[0];
            base.setpoints[1] = safe2[1];
        }

        // P83 certified error bound & tightened projection
        let certified_alarm = self.cert_e.step(rank_u_cert, 0.75)?;
        let mut tight_sp = [0.0_f32; 8];
        project_tightened_safe_f32(
            &base.setpoints,
            self.pipeline.config.conservation_target,
            self.pipeline.config.box_lower,
            self.pipeline.config.box_upper,
            eps_fp.max(1e-5),
            &mut tight_sp,
        )?;
        base.setpoints = tight_sp;
        let mut sum = 0.0_f32;
        for &v in &base.setpoints {
            sum += v;
        }
        base.conserved_sum = sum;
        base.safe_fallback_active = base.safe_fallback_active || certified_alarm;

        Ok(CertifiedClosedLoopDecision {
            base,
            lyapunov_margin_gamma: lyap_gamma,
            log_e_hat: self.cert_e.log_wealth_hat,
            err_bound: self.cert_e.err_bound,
            certified_alarm,
            polarity_regime,
            antipodal_energy,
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

/// Closed-loop telemetry decision embedding Paper 93 (Pontryagin + ZOH CBF) and Paper 106 (FK guard).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalBridgeDecision {
    pub base: ClosedLoopDecision,
    pub pontryagin_power: f64,
    pub fk_margin: f64,
    pub zoh_safe_setpoints: [f32; 8],
}

impl EdgeAiClosedLoopBridge {
    /// Process a PLC telemetry frame with coupled Paper 93 thermal ZOH CBF + Paper 106 FK guard.
    #[allow(clippy::too_many_arguments)]
    pub fn process_frame_thermal_p93_p106(
        &mut self,
        frame: &PlcFrame,
        zoh_guard: &ThermalZohCbfGuard,
        lambda_shadow: f64,
        thermal_sens: f64,
        delta_fk: f64,
        lambda1_k: f64,
        eps_fp: f32,
    ) -> Result<ThermalBridgeDecision, IcsoError> {
        for &c in &frame.channels {
            if !c.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
        }
        let base = self.process_frame(frame)?;
        let fk_margin = certify_fk_network_margin(delta_fk, lambda1_k)?;
        let pontryagin_power = pontryagin_shadow_derate(
            base.setpoints[0] as f64,
            lambda_shadow,
            thermal_sens,
            zoh_guard.u_min,
            zoh_guard.u_max,
        )?;
        let mut zoh_safe_setpoints = [0.0_f32; 8];
        zoh_guard.project_f32(&base.setpoints, eps_fp, &mut zoh_safe_setpoints)?;
        Ok(ThermalBridgeDecision {
            base,
            pontryagin_power,
            fk_margin,
            zoh_safe_setpoints,
        })
    }
}

/// Paper 116 bit-exact integer CDF 5/3 telemetry codec (`#![no_std]`, Zero-Heap).
pub struct Cdf53TelemetryFrame;

impl Cdf53TelemetryFrame {
    pub const CHANNELS: usize = 8;
    pub const WIRE_BYTES: usize = 32;

    /// Encode 8 `i32` ADC sensor samples via reversible CDF 5/3 integer lifting into big-endian bytes,
    /// certifying `max |coeff| <= overflow_bound(b_max, 1)` against integer overflow.
    pub fn encode_cdf53_i32_be(
        samples: &[i32; 8],
        b_max: i64,
        out_bytes: &mut [u8],
    ) -> Result<[i32; 8], IcsoError> {
        if out_bytes.len() < Self::WIRE_BYTES {
            return Err(IcsoError::BufferTooSmall);
        }
        if b_max <= 0 {
            return Err(IcsoError::InvalidConfig);
        }
        let bound = overflow_bound(b_max, 1);
        for &s in samples {
            if (s as i64).abs() > b_max {
                return Err(IcsoError::OverflowRisk);
            }
        }
        let mut coeffs = *samples;
        let mut scratch = [0_i32; 8];
        Cdf53Int.forward_in_place(&mut coeffs, &mut scratch)?;
        for &c in &coeffs {
            if (c as i64).abs() > bound {
                return Err(IcsoError::OverflowRisk);
            }
        }
        for (i, &c) in coeffs.iter().enumerate() {
            let be = c.to_be_bytes();
            let off = i * 4;
            out_bytes[off..off + 4].copy_from_slice(&be);
        }
        Ok(coeffs)
    }

    /// Decode big-endian wire bytes and invert CDF 5/3 lifting bit-exactly (`0`-bit reconstruction error).
    pub fn decode_cdf53_i32_be(in_bytes: &[u8]) -> Result<[i32; 8], IcsoError> {
        if in_bytes.len() < Self::WIRE_BYTES {
            return Err(IcsoError::BufferTooSmall);
        }
        let mut coeffs = [0_i32; 8];
        for (i, slot) in coeffs.iter_mut().enumerate() {
            let off = i * 4;
            *slot = i32::from_be_bytes([
                in_bytes[off],
                in_bytes[off + 1],
                in_bytes[off + 2],
                in_bytes[off + 3],
            ]);
        }
        let mut scratch = [0_i32; 8];
        Cdf53Int.inverse_in_place(&mut coeffs, &mut scratch)?;
        Ok(coeffs)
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

    #[test]
    fn modbus_profinet_endianness_boundaries_and_subnormal_roundtrip() {
        // Explicit Big-Endian wire verification + boundary + subnormal IEEE-754 floats
        let sub_pos = f32::from_bits(1);
        let sub_neg = -f32::from_bits(1);
        let channels = [
            1.0_f32,
            -0.0_f32,
            f32::MIN_POSITIVE,
            f32::MAX * 0.25,
            sub_pos,
            sub_neg,
            -1234.5_f32,
            0.0_f32,
        ];
        let mut adu = [0u8; ModbusTcpCodec::FRAME_LEN];
        ModbusTcpCodec::encode_mbap_write_registers(0x1234, 0x07, 0x0100, &channels, &mut adu);
        // Check big-endian header & channel 0 bytes (1.0f32 == 0x3F800000)
        assert_eq!(&adu[0..2], &[0x12, 0x34]);
        assert_eq!(&adu[13..17], &[0x3F, 0x80, 0x00, 0x00]);
        let (tx, unit, dec) = ModbusTcpCodec::decode_mbap_write_registers(&adu).unwrap();
        assert_eq!((tx, unit), (0x1234, 0x07));
        assert_eq!(dec[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(dec[4].to_bits(), sub_pos.to_bits());
        assert_eq!(dec[5].to_bits(), sub_neg.to_bits());

        // PROFINET Big-Endian frame_id + subnormal wire fidelity
        let mut pn = [0u8; ProfinetFrameCodec::FRAME_LEN];
        ProfinetFrameCodec::encode_rt_frame(0x8000, 1, 0x35, 0x00, &channels, &mut pn).unwrap();
        assert_eq!(&pn[0..2], &[0x80, 0x00]);
        assert_eq!(&pn[2..6], &[0x3F, 0x80, 0x00, 0x00]);
        let (fid, cyc, _, pn_dec) = ProfinetFrameCodec::decode_rt_frame(&pn).unwrap();
        assert_eq!((fid, cyc), (0x8000, 1));
        assert_eq!(pn_dec[4].to_bits(), sub_pos.to_bits());
    }

    #[test]
    fn certified_bridge_hooks_p81_p83_p87_p88() {
        let cfg = IcsoConfig::default();
        let mut bridge = EdgeAiClosedLoopBridge::new(
            PlcVendorTarget::SiemensSimaticEdge,
            PlcProtocol::Profinet,
            cfg,
        )
        .unwrap();

        let nom = PlcFrame {
            seq_id: 0,
            timestamp_ms: 0,
            protocol: PlcProtocol::Profinet,
            channels: [0.5; 8],
        };
        let anti_nom = [-0.5_f32; 8];
        let dec1 = bridge
            .process_frame_certified(&nom, &anti_nom, 1e-4)
            .unwrap();
        assert!(dec1.lyapunov_margin_gamma > 1.0);
        assert_eq!(dec1.antipodal_energy, 0.0);
        assert_eq!(dec1.polarity_regime, TriRegimePolarity::AlignedPositive);
        for &v in &dec1.base.setpoints {
            assert!((0.0..=1.0).contains(&v));
        }

        // Inject sudden polarity flip + antipodal asymmetry attack
        let atk = PlcFrame {
            seq_id: 1,
            timestamp_ms: 10,
            protocol: PlcProtocol::Profinet,
            channels: [-0.8; 8],
        };
        let dec2 = bridge
            .process_frame_certified(&atk, &anti_nom, 1e-4)
            .unwrap();
        assert_eq!(dec2.polarity_regime, TriRegimePolarity::AdversarialNegative);
        assert!(dec2.antipodal_energy > 10.0);
        for &v in &dec2.base.setpoints {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn thermal_p93_p106_hooks_and_p116_bitexact_telemetry() {
        let cfg = IcsoConfig::default();
        let mut bridge = EdgeAiClosedLoopBridge::new(
            PlcVendorTarget::SiemensSimaticEdge,
            PlcProtocol::Profinet,
            cfg,
        )
        .unwrap();
        let zoh = ThermalZohCbfGuard {
            temp_curr_k: 340.0,
            temp_max_k: 350.0,
            temp_amb_nom_k: 300.0,
            delta_amb_k: 5.0,
            a_decay: 0.90,
            b_gain: 5.0,
            u_min: 0.0,
            u_max: 1.0,
        };
        let frame = PlcFrame {
            seq_id: 10,
            timestamp_ms: 100,
            protocol: PlcProtocol::ModbusTcp,
            channels: [0.6; 8],
        };
        let dec = bridge
            .process_frame_thermal_p93_p106(&frame, &zoh, 0.25, 0.4, 0.12, 0.10, 1e-5)
            .unwrap();
        assert!(dec.fk_margin > 0.0);
        assert!(dec.pontryagin_power >= 0.0 && dec.pontryagin_power <= 1.0);
        for &sp in &dec.zoh_safe_setpoints {
            assert!((0.0..=1.0).contains(&sp));
        }

        // NaN / Inf rejection in thermal bridge hook
        let mut bad_nan = frame;
        bad_nan.channels[3] = f32::NAN;
        assert_eq!(
            bridge.process_frame_thermal_p93_p106(&bad_nan, &zoh, 0.25, 0.4, 0.12, 0.10, 1e-5),
            Err(IcsoError::NumericalInstability)
        );
        let mut bad_inf = frame;
        bad_inf.channels[2] = f32::INFINITY;
        assert_eq!(
            bridge.process_frame_thermal_p93_p106(&bad_inf, &zoh, 0.25, 0.4, 0.12, 0.10, 1e-5),
            Err(IcsoError::NumericalInstability)
        );

        // Supercritical FK point rejected
        assert_eq!(
            bridge.process_frame_thermal_p93_p106(&frame, &zoh, 0.25, 0.4, 0.40, 0.10, 1e-5),
            Err(IcsoError::InfeasibleProjection)
        );

        // P116 bit-exact 0-bit integer CDF 5/3 telemetry roundtrip & overflow guard
        let samples = [1024_i32, -2048, 32767, -32768, 512, -256, 4096, -128];
        let mut wire = [0_u8; Cdf53TelemetryFrame::WIRE_BYTES];
        let coeffs = Cdf53TelemetryFrame::encode_cdf53_i32_be(&samples, 32768, &mut wire).unwrap();
        assert_eq!(
            i32::from_be_bytes([wire[0], wire[1], wire[2], wire[3]]),
            coeffs[0]
        );
        let decoded = Cdf53TelemetryFrame::decode_cdf53_i32_be(&wire).unwrap();
        assert_eq!(decoded, samples);

        assert_eq!(
            Cdf53TelemetryFrame::encode_cdf53_i32_be(&samples, 1000, &mut wire),
            Err(IcsoError::OverflowRisk)
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn plc_scan_cycle_under_one_millisecond() {
        extern crate std;
        let cfg = IcsoConfig::default();
        let mut bridge = EdgeAiClosedLoopBridge::new(
            PlcVendorTarget::SiemensSimaticEdge,
            PlcProtocol::Profinet,
            cfg,
        )
        .unwrap();
        let zoh = ThermalZohCbfGuard {
            temp_curr_k: 330.0,
            temp_max_k: 350.0,
            temp_amb_nom_k: 300.0,
            delta_amb_k: 5.0,
            a_decay: 0.90,
            b_gain: 5.0,
            u_min: 0.0,
            u_max: 1.0,
        };
        let frame = PlcFrame {
            seq_id: 1,
            timestamp_ms: 1,
            protocol: PlcProtocol::Profinet,
            channels: [0.4; 8],
        };
        let mut wire = [0_u8; Cdf53TelemetryFrame::WIRE_BYTES];
        let adc = [100_i32, -200, 300, -400, 500, -600, 700, -800];
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            let _ = bridge
                .process_frame_thermal_p93_p106(&frame, &zoh, 0.2, 0.3, 0.1, 0.1, 1e-5)
                .unwrap();
            let _ = Cdf53TelemetryFrame::encode_cdf53_i32_be(&adc, 32768, &mut wire).unwrap();
            let _ = Cdf53TelemetryFrame::decode_cdf53_i32_be(&wire).unwrap();
        }
        let per_frame = t0.elapsed() / 100;
        assert!(
            per_frame < std::time::Duration::from_millis(1),
            "Scan time exceeded 1 ms: {:?}",
            per_frame
        );
    }
}
