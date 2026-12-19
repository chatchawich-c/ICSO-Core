#![no_std]

//! Zero-dependency `#![no_std]` parser for 32-byte aligned `.icso` Edge Binaries.

pub const EDGE_MAGIC: [u8; 4] = *b"ICSO";
pub const EDGE_HEADER_SIZE: usize = 32;
pub const SECTION_HEADER_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeError {
    TooShort,
    BadMagic,
    LengthMismatch,
    UnalignedPayload,
    CrcMismatch,
    TruncatedSection,
    BufferTooSmall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeHeader {
    pub version: u16,
    pub flags_dtype: u16,
    pub model_kind: u32,
    pub payload_len: u32,
    pub crc32: u32,
    pub n_sections: u32,
    pub reserved: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionMeta {
    pub tag: [u8; 4],
    pub dtype_code: u32,
    pub n_elems: u32,
    pub raw_bytes: u32,
    pub data_offset: usize,
}

/// Pure-Rust IEEE 802.3 CRC32 (polynomial 0xEDB88320).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Parse and verify the 32-byte header, 8-byte alignment, and IEEE 802.3 CRC32.
pub fn parse_edge_header(buf: &[u8]) -> Result<EdgeHeader, EdgeError> {
    if buf.len() < EDGE_HEADER_SIZE {
        return Err(EdgeError::TooShort);
    }
    if buf[0..4] != EDGE_MAGIC {
        return Err(EdgeError::BadMagic);
    }
    let header = EdgeHeader {
        version: read_u16_le(&buf[4..6]),
        flags_dtype: read_u16_le(&buf[6..8]),
        model_kind: read_u32_le(&buf[8..12]),
        payload_len: read_u32_le(&buf[12..16]),
        crc32: read_u32_le(&buf[16..20]),
        n_sections: read_u32_le(&buf[20..24]),
        reserved: read_u64_le(&buf[24..32]),
    };
    let plen = header.payload_len as usize;
    if buf.len() != EDGE_HEADER_SIZE + plen {
        return Err(EdgeError::LengthMismatch);
    }
    let payload = &buf[EDGE_HEADER_SIZE..];
    if plen % 8 != 0 {
        return Err(EdgeError::UnalignedPayload);
    }
    if crc32_ieee(payload) != header.crc32 {
        return Err(EdgeError::CrcMismatch);
    }
    Ok(header)
}

/// Iterate section metadata into caller-provided `out` slice (Zero-Heap).
pub fn parse_sections(buf: &[u8], out: &mut [SectionMeta]) -> Result<usize, EdgeError> {
    let hdr = parse_edge_header(buf)?;
    let n_sec = hdr.n_sections as usize;
    if out.len() < n_sec {
        return Err(EdgeError::BufferTooSmall);
    }
    let payload = &buf[EDGE_HEADER_SIZE..];
    let mut off = 0usize;
    for i in 0..n_sec {
        if off + SECTION_HEADER_SIZE > payload.len() {
            return Err(EdgeError::TruncatedSection);
        }
        let sh = &payload[off..off + SECTION_HEADER_SIZE];
        let tag = [sh[0], sh[1], sh[2], sh[3]];
        let dtype_code = read_u32_le(&sh[4..8]);
        let n_elems = read_u32_le(&sh[8..12]);
        let raw_bytes = read_u32_le(&sh[12..16]);
        off += SECTION_HEADER_SIZE;
        let padded = ((raw_bytes as usize) + 7) / 8 * 8;
        if off + padded > payload.len() {
            return Err(EdgeError::TruncatedSection);
        }
        out[i] = SectionMeta {
            tag,
            dtype_code,
            n_elems,
            raw_bytes,
            data_offset: EDGE_HEADER_SIZE + off,
        };
        off += padded;
    }
    Ok(n_sec)
}

/// Read little-endian `f64` elements from a verified section into `dst`.
pub fn read_section_f64(buf: &[u8], sec: &SectionMeta, dst: &mut [f64]) -> Result<usize, EdgeError> {
    let n = sec.n_elems as usize;
    if dst.len() < n || sec.data_offset + n * 8 > buf.len() {
        return Err(EdgeError::BufferTooSmall);
    }
    for i in 0..n {
        let s = sec.data_offset + i * 8;
        dst[i] = f64::from_le_bytes([
            buf[s], buf[s + 1], buf[s + 2], buf[s + 3], buf[s + 4], buf[s + 5], buf[s + 6], buf[s + 7],
        ]);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;

    #[test]
    fn rejects_bad_magic_unaligned_and_corrupt_crc() {
        let mut buf = [0u8; 40];
        buf[0..4].copy_from_slice(b"NOPE");
        assert_eq!(parse_edge_header(&buf), Err(EdgeError::BadMagic));

        let mut unaligned = [0u8; 35];
        unaligned[0..4].copy_from_slice(&EDGE_MAGIC);
        unaligned[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(parse_edge_header(&unaligned), Err(EdgeError::UnalignedPayload));

        let payload = [1u8; 8];
        let crc = crc32_ieee(&payload);
        let mut valid = [0u8; 40];
        valid[0..4].copy_from_slice(&EDGE_MAGIC);
        valid[12..16].copy_from_slice(&8u32.to_le_bytes());
        valid[16..20].copy_from_slice(&crc.to_le_bytes());
        valid[32..40].copy_from_slice(&payload);
        assert!(parse_edge_header(&valid).is_ok());

        valid[35] ^= 0x01;
        assert_eq!(parse_edge_header(&valid), Err(EdgeError::CrcMismatch));
    }

    #[test]
    fn parses_python_generated_edge_binary_when_present() {
        if let Ok(path) = std::env::var("ICSO_PARITY_BIN") {
            let bytes = std::fs::read(&path).expect("read ICSO_PARITY_BIN");
            let hdr = parse_edge_header(&bytes).expect("valid header");
            assert_eq!(hdr.version, 1);
            let mut secs = [SectionMeta {
                tag: [0; 4],
                dtype_code: 0,
                n_elems: 0,
                raw_bytes: 0,
                data_offset: 0,
            }; 8];
            let n = parse_sections(&bytes, &mut secs).expect("parse sections");
            assert!(n >= 2);
            let mut vals = [0.0f64; 16];
            let count = read_section_f64(&bytes, &secs[0], &mut vals).expect("read f64");
            assert_eq!(count, 3);
            assert!((vals[0] - 0.8).abs() < 1e-12);
            assert!((vals[1] - 0.6).abs() < 1e-12);
            assert!((vals[2] - 0.0).abs() < 1e-12);
        }
    }
}
