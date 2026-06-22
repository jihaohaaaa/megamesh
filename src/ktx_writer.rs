use anyhow::{Context, Result, ensure};
use half::f16;
use std::fs;
use std::path::Path;

pub(crate) const FACE_COUNT: usize = 6;

const KTX2_IDENTIFIER: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];
const HEADER_LENGTH: usize = 80;
const LEVEL_INDEX_LENGTH: usize = 24;

const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: u32 = 123;

const DFD_R8G8B8A8_UNORM: &[u8] = &[
    0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x58, 0x00, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x08, 0x00, 0x07, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x10, 0x00, 0x07, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x18, 0x00, 0x07, 0x0f,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00,
];

const DFD_E5B9G9R9_UFLOAT_PACK32: &[u8] = &[
    0x7c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x78, 0x00, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x1b, 0x00, 0x04, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x09, 0x00, 0x08, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x1b, 0x00, 0x04, 0x21,
    0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x12, 0x00, 0x08, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x1b, 0x00, 0x04, 0x22,
    0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00,
];

const DFD_R16G16B16A16_SFLOAT: &[u8] = &[
    0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x58, 0x00, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0xc0,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x10, 0x00, 0x0f, 0xc1,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x20, 0x00, 0x0f, 0xc2,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x30, 0x00, 0x0f, 0xcf,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f,
];

const DFD_R32G32B32A32_SFLOAT: &[u8] = &[
    0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x58, 0x00, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, 0xc0,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x20, 0x00, 0x1f, 0xc1,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x40, 0x00, 0x1f, 0xc2,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f, 0x60, 0x00, 0x1f, 0xcf,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x80, 0x3f,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LevelIndex {
    byte_offset: u64,
    byte_length: u64,
    uncompressed_byte_length: u64,
}

impl LevelIndex {
    fn as_bytes(self) -> [u8; LEVEL_INDEX_LENGTH] {
        let mut bytes = [0; LEVEL_INDEX_LENGTH];
        bytes[0..8].copy_from_slice(&self.byte_offset.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.byte_length.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.uncompressed_byte_length.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KtxFormat {
    R8G8B8A8Unorm,
    R9G9B9E5Ufloat,
    R16G16B16A16Sfloat,
    R32G32B32A32Sfloat,
}

impl KtxFormat {
    fn vk_format_value(self) -> u32 {
        match self {
            KtxFormat::R8G8B8A8Unorm => VK_FORMAT_R8G8B8A8_UNORM,
            KtxFormat::R9G9B9E5Ufloat => VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
            KtxFormat::R16G16B16A16Sfloat => VK_FORMAT_R16G16B16A16_SFLOAT,
            KtxFormat::R32G32B32A32Sfloat => VK_FORMAT_R32G32B32A32_SFLOAT,
        }
    }

    fn type_size(self) -> u32 {
        match self {
            KtxFormat::R8G8B8A8Unorm => 1,
            KtxFormat::R9G9B9E5Ufloat => 4,
            KtxFormat::R16G16B16A16Sfloat => 2,
            KtxFormat::R32G32B32A32Sfloat => 4,
        }
    }

    pub(crate) fn bytes_per_pixel(self) -> usize {
        match self {
            KtxFormat::R8G8B8A8Unorm | KtxFormat::R9G9B9E5Ufloat => 4,
            KtxFormat::R16G16B16A16Sfloat => 8,
            KtxFormat::R32G32B32A32Sfloat => 16,
        }
    }

    fn dfd_bytes(self) -> &'static [u8] {
        match self {
            KtxFormat::R8G8B8A8Unorm => DFD_R8G8B8A8_UNORM,
            KtxFormat::R9G9B9E5Ufloat => DFD_E5B9G9R9_UFLOAT_PACK32,
            KtxFormat::R16G16B16A16Sfloat => DFD_R16G16B16A16_SFLOAT,
            KtxFormat::R32G32B32A32Sfloat => DFD_R32G32B32A32_SFLOAT,
        }
    }

    #[cfg(test)]
    fn vk_format(self) -> ktx2::Format {
        match self {
            KtxFormat::R8G8B8A8Unorm => ktx2::Format::R8G8B8A8_UNORM,
            KtxFormat::R9G9B9E5Ufloat => ktx2::Format::E5B9G9R9_UFLOAT_PACK32,
            KtxFormat::R16G16B16A16Sfloat => ktx2::Format::R16G16B16A16_SFLOAT,
            KtxFormat::R32G32B32A32Sfloat => ktx2::Format::R32G32B32A32_SFLOAT,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CubeMip {
    pub(crate) size: u32,
    /// Face-major RGBA32F texels.
    pub(crate) rgba32f: Vec<[f32; 4]>,
}

pub(crate) fn write_cubemap(path: &Path, format: KtxFormat, mips: &[CubeMip]) -> Result<()> {
    fs::write(path, encode_cubemap(format, mips)?)
        .with_context(|| format!("failed to write {}", path.display()))
}

pub(crate) fn encode_cubemap(format: KtxFormat, mips: &[CubeMip]) -> Result<Vec<u8>> {
    ensure!(
        !mips.is_empty(),
        "cubemap must contain at least one mip level"
    );

    let width = mips[0].size;
    ensure!(width > 0, "cubemap width must be non-zero");

    for (index, mip) in mips.iter().enumerate() {
        let expected_size = (width >> index).max(1);
        ensure!(
            mip.size == expected_size,
            "mip {index} has size {}, expected {expected_size}",
            mip.size
        );
        let expected_texels = FACE_COUNT * mip.size as usize * mip.size as usize;
        ensure!(
            mip.rgba32f.len() == expected_texels,
            "mip {index} has {} texels, expected {expected_texels}",
            mip.rgba32f.len()
        );
    }

    let dfd_bytes = format.dfd_bytes();

    let mut encoded_mips = Vec::with_capacity(mips.len());
    for mip in mips {
        encoded_mips.push(encode_mip(format, mip));
    }

    let level_count = encoded_mips.len();
    let mut level_indices = vec![
        LevelIndex {
            byte_offset: 0,
            byte_length: 0,
            uncompressed_byte_length: 0,
        };
        level_count
    ];

    let dfd_offset = HEADER_LENGTH + level_count * LEVEL_INDEX_LENGTH;
    let mut data_offset = dfd_offset + dfd_bytes.len();
    let mut level_payloads = vec![Vec::<u8>::new(); level_count];

    for level in (0..level_count).rev() {
        data_offset = align_to(data_offset, 8);
        let payload = std::mem::take(&mut encoded_mips[level]);
        let length = payload.len() as u64;
        level_indices[level] = LevelIndex {
            byte_offset: data_offset as u64,
            byte_length: length,
            uncompressed_byte_length: length,
        };
        level_payloads[level] = payload;
        data_offset += length as usize;
    }

    let header = header_bytes(
        format,
        width,
        level_count as u32,
        dfd_offset,
        dfd_bytes.len(),
    )?;

    let mut bytes = Vec::with_capacity(data_offset);
    bytes.extend_from_slice(&header);
    for level_index in &level_indices {
        bytes.extend_from_slice(&level_index.as_bytes());
    }
    bytes.extend_from_slice(dfd_bytes);

    let mut physical_level_order = (0..level_count).collect::<Vec<_>>();
    physical_level_order.sort_by_key(|&level| level_indices[level].byte_offset);
    for level in physical_level_order {
        let level_index = &level_indices[level];
        let payload = &level_payloads[level];
        let offset = level_index.byte_offset as usize;
        if bytes.len() < offset {
            bytes.resize(offset, 0);
        }
        bytes.extend_from_slice(payload);
    }

    Ok(bytes)
}

fn encode_mip(format: KtxFormat, mip: &CubeMip) -> Vec<u8> {
    let mut out = Vec::with_capacity(mip.rgba32f.len() * format.bytes_per_pixel());
    for texel in &mip.rgba32f {
        match format {
            KtxFormat::R8G8B8A8Unorm => {
                for channel in texel {
                    out.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
            KtxFormat::R9G9B9E5Ufloat => {
                out.extend_from_slice(&pack_rgb9e5(texel[0], texel[1], texel[2]).to_le_bytes());
            }
            KtxFormat::R16G16B16A16Sfloat => {
                for channel in texel {
                    out.extend_from_slice(&f16::from_f32(*channel).to_bits().to_le_bytes());
                }
            }
            KtxFormat::R32G32B32A32Sfloat => {
                for channel in texel {
                    out.extend_from_slice(&channel.to_le_bytes());
                }
            }
        }
    }
    out
}

fn header_bytes(
    format: KtxFormat,
    width: u32,
    level_count: u32,
    dfd_offset: usize,
    dfd_length: usize,
) -> Result<[u8; HEADER_LENGTH]> {
    ensure!(
        dfd_offset <= u32::MAX as usize,
        "DFD offset exceeds KTX2 32-bit header field"
    );
    ensure!(
        dfd_length <= u32::MAX as usize,
        "DFD length exceeds KTX2 32-bit header field"
    );

    let mut bytes = [0; HEADER_LENGTH];
    bytes[0..12].copy_from_slice(&KTX2_IDENTIFIER);
    write_u32(&mut bytes, 12, format.vk_format_value());
    write_u32(&mut bytes, 16, format.type_size());
    write_u32(&mut bytes, 20, width);
    write_u32(&mut bytes, 24, width);
    write_u32(&mut bytes, 28, 0);
    write_u32(&mut bytes, 32, 0);
    write_u32(&mut bytes, 36, FACE_COUNT as u32);
    write_u32(&mut bytes, 40, level_count);
    write_u32(&mut bytes, 44, 0);
    write_u32(&mut bytes, 48, dfd_offset as u32);
    write_u32(&mut bytes, 52, dfd_length as u32);
    write_u32(&mut bytes, 56, 0);
    write_u32(&mut bytes, 60, 0);
    write_u64(&mut bytes, 64, 0);
    write_u64(&mut bytes, 72, 0);
    Ok(bytes)
}

fn write_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn pack_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    const N: f32 = 9.0;
    const B: f32 = 15.0;
    const MAX: f32 = 65408.0;

    let red_c = r.clamp(0.0, MAX);
    let green_c = g.clamp(0.0, MAX);
    let blue_c = b.clamp(0.0, MAX);
    let max_c = red_c.max(green_c).max(blue_c);

    let exp_shared_p = max_c.log2().floor().max(-16.0) + 16.0;
    let max_s = (max_c / 2.0_f32.powf(exp_shared_p - B - N) + 0.5).floor();
    let exp_shared = if max_s < 512.0 {
        exp_shared_p
    } else {
        exp_shared_p + 1.0
    };
    let scale = 2.0_f32.powf(exp_shared - B - N);

    let packed_r = (red_c / scale + 0.5).floor() as u32;
    let packed_g = (green_c / scale + 0.5).floor() as u32;
    let packed_b = (blue_c / scale + 0.5).floor() as u32;
    let packed_e = exp_shared as u32;

    packed_r | (packed_g << 9) | (packed_b << 18) | (packed_e << 27)
}

fn align_to(value: usize, alignment: usize) -> usize {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mips() -> Vec<CubeMip> {
        vec![
            CubeMip {
                size: 2,
                rgba32f: vec![[0.25, 0.5, 1.0, 1.0]; FACE_COUNT * 4],
            },
            CubeMip {
                size: 1,
                rgba32f: vec![[1.0, 0.0, 0.5, 1.0]; FACE_COUNT],
            },
        ]
    }

    fn read_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    fn read_u64(bytes: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    }

    fn level_index(bytes: &[u8], level: usize) -> LevelIndex {
        let offset = HEADER_LENGTH + level * LEVEL_INDEX_LENGTH;
        LevelIndex {
            byte_offset: read_u64(bytes, offset),
            byte_length: read_u64(bytes, offset + 8),
            uncompressed_byte_length: read_u64(bytes, offset + 16),
        }
    }

    #[test]
    fn writes_parseable_ktx2_for_all_formats() {
        for format in [
            KtxFormat::R8G8B8A8Unorm,
            KtxFormat::R9G9B9E5Ufloat,
            KtxFormat::R16G16B16A16Sfloat,
            KtxFormat::R32G32B32A32Sfloat,
        ] {
            let bytes = encode_cubemap(format, &test_mips()).unwrap();
            let reader = ktx2::Reader::new(bytes.as_slice()).unwrap();
            let header = reader.header();
            assert_eq!(header.format, Some(format.vk_format()));
            assert_eq!(header.pixel_width, 2);
            assert_eq!(header.pixel_height, 2);
            assert_eq!(header.face_count, FACE_COUNT as u32);
            assert_eq!(header.level_count, 2);
            assert_eq!(header.supercompression_scheme, None);

            let levels = reader.levels().collect::<Vec<_>>();
            assert_eq!(levels.len(), 2);
            assert_eq!(
                levels[0].data.len(),
                FACE_COUNT * 2 * 2 * format.bytes_per_pixel()
            );
            assert_eq!(levels[1].data.len(), FACE_COUNT * format.bytes_per_pixel());
        }
    }

    #[test]
    fn face_order_is_preserved_within_level_payload() {
        let mut texels = Vec::new();
        for face in 0..FACE_COUNT {
            texels.extend([[face as f32 / 10.0, 0.0, 0.0, 1.0]; 4]);
        }
        let bytes = encode_cubemap(
            KtxFormat::R8G8B8A8Unorm,
            &[CubeMip {
                size: 2,
                rgba32f: texels,
            }],
        )
        .unwrap();
        let reader = ktx2::Reader::new(bytes.as_slice()).unwrap();
        let level = reader.levels().next().unwrap();
        let face_stride = 2 * 2 * 4;
        for face in 0..FACE_COUNT {
            assert_eq!(
                level.data[face * face_stride],
                (face as f32 * 25.5).round() as u8
            );
        }
    }

    #[test]
    fn header_index_dfd_and_alignment_are_correct() {
        let bytes = encode_cubemap(KtxFormat::R16G16B16A16Sfloat, &test_mips()).unwrap();
        let reader = ktx2::Reader::new(bytes.as_slice()).unwrap();
        let header = reader.header();

        assert_eq!(read_u32(&bytes, 12), VK_FORMAT_R16G16B16A16_SFLOAT);
        assert_eq!(read_u32(&bytes, 16), 2);
        assert_eq!(
            header.index.dfd_byte_offset as usize,
            HEADER_LENGTH + 2 * LEVEL_INDEX_LENGTH
        );
        assert_eq!(
            header.index.dfd_byte_length as usize,
            DFD_R16G16B16A16_SFLOAT.len()
        );
        assert_eq!(header.index.kvd_byte_offset, 0);
        assert_eq!(header.index.kvd_byte_length, 0);
        assert_eq!(header.index.sgd_byte_offset, 0);
        assert_eq!(header.index.sgd_byte_length, 0);
        assert_eq!(
            read_u32(&bytes, header.index.dfd_byte_offset as usize) as usize,
            DFD_R16G16B16A16_SFLOAT.len()
        );

        let level0 = level_index(&bytes, 0);
        let level1 = level_index(&bytes, 1);
        assert_eq!(level0.byte_length, (FACE_COUNT * 2 * 2 * 8) as u64);
        assert_eq!(level1.byte_length, (FACE_COUNT * 8) as u64);
        assert_eq!(level0.byte_length, level0.uncompressed_byte_length);
        assert_eq!(level1.byte_length, level1.uncompressed_byte_length);
        assert_eq!(level0.byte_offset % 8, 0);
        assert_eq!(level1.byte_offset % 8, 0);
        assert!(level1.byte_offset < level0.byte_offset);
        assert_eq!(bytes.len() as u64, level0.byte_offset + level0.byte_length);
    }

    #[test]
    fn single_mip_data_starts_at_8_byte_aligned_dfd_end() {
        let bytes = encode_cubemap(
            KtxFormat::R16G16B16A16Sfloat,
            &[CubeMip {
                size: 2,
                rgba32f: vec![[0.25, 0.5, 1.0, 1.0]; FACE_COUNT * 4],
            }],
        )
        .unwrap();
        let header = ktx2::Reader::new(bytes.as_slice()).unwrap().header();
        let level0 = level_index(&bytes, 0);
        let expected_offset = align_to(
            header.index.dfd_byte_offset as usize + header.index.dfd_byte_length as usize,
            8,
        );

        assert_eq!(level0.byte_offset, expected_offset as u64);
        assert_eq!(level0.byte_offset, 200);
    }

    #[test]
    fn target_formats_use_expected_vk_formats_type_sizes_and_payload_lengths() {
        for (format, vk_format, type_size, bytes_per_pixel) in [
            (KtxFormat::R8G8B8A8Unorm, VK_FORMAT_R8G8B8A8_UNORM, 1, 4),
            (
                KtxFormat::R9G9B9E5Ufloat,
                VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
                4,
                4,
            ),
            (
                KtxFormat::R16G16B16A16Sfloat,
                VK_FORMAT_R16G16B16A16_SFLOAT,
                2,
                8,
            ),
            (
                KtxFormat::R32G32B32A32Sfloat,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                4,
                16,
            ),
        ] {
            let bytes = encode_cubemap(format, &test_mips()).unwrap();
            assert_eq!(read_u32(&bytes, 12), vk_format);
            assert_eq!(read_u32(&bytes, 16), type_size);

            let reader = ktx2::Reader::new(bytes.as_slice()).unwrap();
            let header = reader.header();
            assert_eq!(header.format, Some(format.vk_format()));
            assert_eq!(header.type_size, type_size);

            let levels = reader.levels().collect::<Vec<_>>();
            assert_eq!(levels[0].data.len(), FACE_COUNT * 2 * 2 * bytes_per_pixel);
            assert_eq!(levels[1].data.len(), FACE_COUNT * bytes_per_pixel);
        }
    }

    #[test]
    fn rgb9e5_pack_matches_expected_zero_and_white() {
        assert_eq!(pack_rgb9e5(0.0, 0.0, 0.0), 0);
        assert_eq!(pack_rgb9e5(1.0, 1.0, 1.0), 0x8402_0100);
    }
}
