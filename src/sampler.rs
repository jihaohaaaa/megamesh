use crate::generator::Distribution;
use crate::ktx_writer::{CubeMip, FACE_COUNT};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgb, RgbImage};
use std::sync::mpsc;
use wgpu::util::{DeviceExt, DownloadBuffer};

const WORKGROUP_SIZE: u32 = 64;
const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65_535;

pub(crate) struct SampleInput {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba32f: Vec<[f32; 4]>,
}

pub(crate) struct SampleSettings {
    pub(crate) cubemap_resolution: u32,
    pub(crate) mip_level_count: u32,
    pub(crate) sample_count: u32,
    pub(crate) distribution: Option<Distribution>,
    pub(crate) lod_bias: f32,
}

pub(crate) struct SampleResult {
    pub(crate) mips: Vec<CubeMip>,
    pub(crate) lut: Option<RgbImage>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    input_width: u32,
    input_height: u32,
    face_size: u32,
    sample_count: u32,
    mip_level: u32,
    mip_count: u32,
    distribution: u32,
    dispatch_width: u32,
    lod_bias: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

pub(crate) fn sample(input: &SampleInput, settings: &SampleSettings) -> Result<SampleResult> {
    pollster::block_on(sample_async(input, settings))
}

async fn sample_async(input: &SampleInput, settings: &SampleSettings) -> Result<SampleResult> {
    ensure!(
        input.width > 0 && input.height > 0,
        "input image must be non-empty"
    );
    ensure!(
        input.rgba32f.len() == input.width as usize * input.height as usize,
        "input image dimensions do not match pixel buffer length"
    );
    ensure!(
        settings.cubemap_resolution > 0,
        "cubemap resolution must be non-zero"
    );

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })
        .await
        .context("failed to find a suitable GPU adapter")?;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("IBL sampler device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .context("failed to create GPU device")?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("IBL sampler shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("IBL sampler bind group layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, true),
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("IBL sampler pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("IBL sampler pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("IBL input panorama"),
        contents: bytemuck::cast_slice(&input.rgba32f),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mip_count = effective_mip_count(settings);
    let mut mips = Vec::with_capacity(mip_count as usize);
    let mut lut = None;

    for mip_level in 0..mip_count {
        let face_size = (settings.cubemap_resolution >> mip_level).max(1);
        let texel_count = FACE_COUNT * face_size as usize * face_size as usize;
        let output_size = (texel_count * std::mem::size_of::<[f32; 4]>()) as u64;
        let (workgroups_x, workgroups_y, dispatch_width) = dispatch_grid(texel_count)?;
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IBL output mip"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let lut_size = settings.cubemap_resolution as usize * settings.cubemap_resolution as usize;
        let lut_buffer_size = (lut_size.max(1) * std::mem::size_of::<u32>()) as u64;
        let lut_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IBL output LUT"),
            size: lut_buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let params = Params {
            input_width: input.width,
            input_height: input.height,
            face_size,
            sample_count: settings.sample_count.max(1),
            mip_level,
            mip_count,
            distribution: settings.distribution.map(distribution_id).unwrap_or(0),
            dispatch_width,
            lod_bias: settings.lod_bias,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("IBL sampler params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("IBL sampler bind group"),
            layout: &bind_group_layout,
            entries: &[
                bind_entry(0, &input_buffer),
                bind_entry(1, &output_buffer),
                bind_entry(2, &lut_buffer),
                bind_entry(3, &params_buffer),
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("IBL sampler command encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("IBL sampler compute pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }
        queue.submit(Some(encoder.finish()));

        let bytes = read_buffer(&device, &queue, &output_buffer, output_size)?;
        let mut rgba32f = Vec::with_capacity(texel_count);
        for chunk in bytes.chunks_exact(16) {
            rgba32f.push([
                f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                f32::from_le_bytes(chunk[12..16].try_into().unwrap()),
            ]);
        }
        mips.push(CubeMip {
            size: face_size,
            rgba32f,
        });

        if mip_level == 0
            && settings
                .distribution
                .is_some_and(Distribution::produces_lut)
        {
            let lut_bytes = read_buffer(&device, &queue, &lut_buffer, lut_buffer_size)?;
            let mut image =
                ImageBuffer::new(settings.cubemap_resolution, settings.cubemap_resolution);
            for (index, pixel) in image.pixels_mut().enumerate() {
                let base = index * 4;
                let packed = u32::from_le_bytes(lut_bytes[base..base + 4].try_into().unwrap());
                *pixel = Rgb([
                    (packed & 0xff) as u8,
                    ((packed >> 8) & 0xff) as u8,
                    ((packed >> 16) & 0xff) as u8,
                ]);
            }
            lut = Some(image);
        }
    }

    Ok(SampleResult { mips, lut })
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    DownloadBuffer::read_buffer(device, queue, &buffer.slice(0..size), move |result| {
        let _ = sender.send(result.map(|download| download.to_vec()));
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .context("failed to poll GPU device")?;
    receiver
        .recv()
        .context("failed to receive GPU readback")?
        .context("failed to map GPU readback buffer")
}

fn effective_mip_count(settings: &SampleSettings) -> u32 {
    if matches!(settings.distribution, Some(Distribution::Lambertian)) {
        return 1;
    }

    let full_chain = 32 - settings.cubemap_resolution.leading_zeros();
    settings.mip_level_count.max(1).min(full_chain)
}

fn distribution_id(distribution: Distribution) -> u32 {
    match distribution {
        Distribution::Lambertian => 1,
        Distribution::Ggx => 2,
        Distribution::Charlie => 3,
    }
}

fn dispatch_grid(item_count: usize) -> Result<(u32, u32, u32)> {
    ensure!(
        item_count <= u32::MAX as usize,
        "compute dispatch item count is too large"
    );

    let workgroup_count = (item_count as u32).div_ceil(WORKGROUP_SIZE);
    let workgroups_x = workgroup_count.clamp(1, MAX_WORKGROUPS_PER_DIMENSION);
    let workgroups_y = workgroup_count.div_ceil(workgroups_x).max(1);
    ensure!(
        workgroups_y <= MAX_WORKGROUPS_PER_DIMENSION,
        "compute dispatch grid is too large"
    );

    let dispatch_width = workgroups_x * WORKGROUP_SIZE;
    ensure!(
        workgroups_y as u64 * dispatch_width as u64 <= u32::MAX as u64,
        "compute dispatch grid is too large"
    );

    Ok((workgroups_x, workgroups_y, dispatch_width))
}

pub(crate) fn rgba32f_from_image(image: &image::DynamicImage) -> SampleInput {
    let image = image.to_rgba32f();
    let rgba32f = image
        .pixels()
        .map(|pixel| [pixel.0[0], pixel.0[1], pixel.0[2], pixel.0[3]])
        .collect();
    SampleInput {
        width: image.width(),
        height: image.height(),
        rgba32f,
    }
}

const SHADER: &str = include_str!("shaders/ibl_sampler.wgsl");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ktx_writer::{self, KtxFormat};
    use image::{DynamicImage, ImageFormat};
    use std::io::Cursor;

    fn synthetic_panorama() -> SampleInput {
        let width = 8;
        let height = 4;
        let mut rgba32f = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                rgba32f.push([
                    x as f32 / (width - 1) as f32,
                    y as f32 / (height - 1) as f32,
                    0.25,
                    1.0,
                ]);
            }
        }

        SampleInput {
            width: width as u32,
            height: height as u32,
            rgba32f,
        }
    }

    #[test]
    fn dispatch_grid_splits_large_outputs_across_two_dimensions() {
        let texel_count = FACE_COUNT * 1024 * 1024;
        let (workgroups_x, workgroups_y, dispatch_width) = dispatch_grid(texel_count).unwrap();

        assert_eq!(workgroups_x, MAX_WORKGROUPS_PER_DIMENSION);
        assert_eq!(workgroups_y, 2);
        assert_eq!(
            dispatch_width,
            MAX_WORKGROUPS_PER_DIMENSION * WORKGROUP_SIZE
        );
        assert!(workgroups_x <= MAX_WORKGROUPS_PER_DIMENSION);
        assert!(workgroups_y <= MAX_WORKGROUPS_PER_DIMENSION);
        assert!(workgroups_y as usize * dispatch_width as usize >= texel_count);
    }

    #[test]
    fn samples_all_distributions_and_writes_parseable_artifacts() {
        let input = synthetic_panorama();

        for distribution in [
            None,
            Some(Distribution::Lambertian),
            Some(Distribution::Ggx),
            Some(Distribution::Charlie),
        ] {
            let settings = SampleSettings {
                cubemap_resolution: 2,
                mip_level_count: 2,
                sample_count: 8,
                distribution,
                lod_bias: 0.0,
            };
            let result = sample(&input, &settings).unwrap();
            let expected_mip_count = if matches!(distribution, Some(Distribution::Lambertian)) {
                1
            } else {
                2
            };

            assert_eq!(result.mips.len(), expected_mip_count);
            assert_eq!(result.mips[0].size, 2);
            assert_eq!(result.mips[0].rgba32f.len(), FACE_COUNT * 2 * 2);
            if expected_mip_count == 2 {
                assert_eq!(result.mips[1].size, 1);
                assert_eq!(result.mips[1].rgba32f.len(), FACE_COUNT);
            }
            for mip in &result.mips {
                for pixel in &mip.rgba32f {
                    assert!(pixel.iter().all(|channel| channel.is_finite()));
                }
            }

            let ktx =
                ktx_writer::encode_cubemap(KtxFormat::R16G16B16A16Sfloat, &result.mips).unwrap();
            let reader = ktx2::Reader::new(ktx.as_slice()).unwrap();
            assert_eq!(reader.header().face_count, FACE_COUNT as u32);
            assert_eq!(reader.header().level_count as usize, expected_mip_count);

            match (distribution, result.lut) {
                (None, None) | (Some(Distribution::Lambertian), None) => {}
                (Some(distribution), Some(lut)) if distribution.produces_lut() => {
                    assert_eq!(lut.dimensions(), (2, 2));
                    let mut png = Cursor::new(Vec::new());
                    DynamicImage::ImageRgb8(lut)
                        .write_to(&mut png, ImageFormat::Png)
                        .unwrap();
                    image::load_from_memory_with_format(png.get_ref(), ImageFormat::Png).unwrap();
                }
                _ => panic!("unexpected LUT state for {distribution:?}"),
            }
        }
    }
}
