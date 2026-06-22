use crate::generator::Distribution;
use crate::ktx_writer::{self, KtxFormat};
use crate::sampler::{self, SampleSettings};
use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use image::{GenericImageView, ImageReader};
use std::fs;
use std::path::{Path, PathBuf};

const MAX_IMAGE_SIZE: u32 = 4096;
const SAMPLE_COUNT: u32 = 1024;
const MAX_LUT_MEAN_ABSOLUTE_ERROR: f64 = 0.05;

#[test]
#[ignore = "runs the full static EXR suite and writes generated artifacts"]
fn generate_static_exr_suite_outputs() -> Result<()> {
    let input_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test_suite_static");
    let output_root = input_dir.join("generated_by_tests");
    fs::create_dir_all(&output_root)
        .with_context(|| format!("failed to create {}", output_root.display()))?;

    let mut inputs = fs::read_dir(&input_dir)
        .with_context(|| format!("failed to read {}", input_dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    inputs.retain(|path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exr"))
    });
    inputs.sort();

    ensure!(
        !inputs.is_empty(),
        "no EXR files found in {}",
        input_dir.display()
    );

    for input in inputs {
        generate_one(&input, &output_root)?;
    }

    Ok(())
}

fn generate_one(input_path: &Path, output_root: &Path) -> Result<()> {
    let stem = input_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .context("input file stem is not valid UTF-8")?;
    let output_dir = output_root.join(stem);
    fs::create_dir_all(&output_dir)
        .with_context(|| format!("failed to create {}", output_dir.display()))?;

    let mut image = ImageReader::open(input_path)
        .with_context(|| format!("failed to open {}", input_path.display()))?
        .with_guessed_format()
        .context("failed to guess image format")?
        .decode()
        .context("failed to decode image")?;
    image = image.resize(MAX_IMAGE_SIZE, MAX_IMAGE_SIZE, FilterType::Lanczos3);

    let cubemap_resolution = (image.height() / 2).max(1);
    let mip_level_count = default_mip_level_count(cubemap_resolution);
    let sample_input = sampler::rgba32f_from_image(&image);

    let base = generate_output(
        &sample_input,
        SampleSettings {
            cubemap_resolution,
            mip_level_count,
            sample_count: 1,
            distribution: None,
            lod_bias: 0.0,
        },
        &output_dir.join(format!("{stem}_cubemap.ktx2")),
        None,
    )?;
    validate_against_reference(
        &base,
        &input_path.with_file_name(format!("{stem}_cubemap.ktx2")),
    )?;

    let diffuse = generate_output(
        &sample_input,
        SampleSettings {
            cubemap_resolution,
            mip_level_count,
            sample_count: SAMPLE_COUNT,
            distribution: Some(Distribution::Lambertian),
            lod_bias: 0.0,
        },
        &output_dir.join(format!("{stem}_diffuse.ktx2")),
        None,
    )?;
    validate_against_reference(
        &diffuse,
        &input_path.with_file_name(format!("{stem}_diffuse.ktx2")),
    )?;

    let specular_lut = output_dir.join(format!("{stem}_specular_lut.png"));
    let specular = generate_output(
        &sample_input,
        SampleSettings {
            cubemap_resolution,
            mip_level_count,
            sample_count: SAMPLE_COUNT,
            distribution: Some(Distribution::Ggx),
            lod_bias: 0.0,
        },
        &output_dir.join(format!("{stem}_specular.ktx2")),
        Some(&specular_lut),
    )?;
    validate_against_reference(
        &specular,
        &input_path.with_file_name(format!("{stem}_specular.ktx2")),
    )?;
    validate_png(
        &specular_lut,
        &input_path.with_file_name(format!("{stem}_specular_lut.png")),
    )?;

    Ok(())
}

fn generate_output(
    input: &sampler::SampleInput,
    settings: SampleSettings,
    cubemap_path: &Path,
    lut_path: Option<&Path>,
) -> Result<KtxSummary> {
    let result = sampler::sample(input, &settings).context("sampler failed")?;
    ktx_writer::write_cubemap(cubemap_path, KtxFormat::R16G16B16A16Sfloat, &result.mips)
        .with_context(|| format!("failed to write {}", cubemap_path.display()))?;

    let summary = summarize_ktx(cubemap_path)?;
    ensure!(
        summary.face_count == 6,
        "{} is not a cubemap",
        cubemap_path.display()
    );
    ensure!(
        summary.level_count == result.mips.len() as u32,
        "{} mip count does not match sampler output",
        cubemap_path.display()
    );

    if let Some(lut_path) = lut_path {
        let lut = result.lut.context("sampler did not return a LUT")?;
        lut.save(lut_path)
            .with_context(|| format!("failed to write {}", lut_path.display()))?;
    }

    Ok(summary)
}

#[derive(Debug)]
struct KtxSummary {
    format: Option<ktx2::Format>,
    pixel_width: u32,
    pixel_height: u32,
    face_count: u32,
    level_count: u32,
    level_lengths: Vec<usize>,
}

fn summarize_ktx(path: &Path) -> Result<KtxSummary> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let reader = ktx2::Reader::new(bytes.as_slice())
        .with_context(|| format!("failed to parse {}", path.display()))?;
    let header = reader.header();
    Ok(KtxSummary {
        format: header.format,
        pixel_width: header.pixel_width,
        pixel_height: header.pixel_height,
        face_count: header.face_count,
        level_count: header.level_count,
        level_lengths: reader.levels().map(|level| level.data.len()).collect(),
    })
}

fn validate_against_reference(generated: &KtxSummary, reference_path: &Path) -> Result<()> {
    let reference = summarize_ktx(reference_path)?;
    ensure!(
        generated.format == reference.format,
        "format mismatch against {}: generated {:?}, reference {:?}",
        reference_path.display(),
        generated.format,
        reference.format
    );
    ensure!(
        generated.pixel_width == reference.pixel_width
            && generated.pixel_height == reference.pixel_height,
        "dimensions mismatch against {}: generated {}x{}, reference {}x{}",
        reference_path.display(),
        generated.pixel_width,
        generated.pixel_height,
        reference.pixel_width,
        reference.pixel_height
    );
    ensure!(
        generated.face_count == reference.face_count,
        "face count mismatch against {}",
        reference_path.display()
    );
    ensure!(
        generated.level_count == reference.level_count,
        "mip count mismatch against {}: generated {}, reference {}",
        reference_path.display(),
        generated.level_count,
        reference.level_count
    );
    ensure!(
        generated.level_lengths == reference.level_lengths,
        "mip payload sizes mismatch against {}",
        reference_path.display()
    );
    Ok(())
}

fn validate_png(generated_path: &Path, reference_path: &Path) -> Result<()> {
    let generated = image::open(generated_path)
        .with_context(|| format!("failed to open {}", generated_path.display()))?;
    let reference = image::open(reference_path)
        .with_context(|| format!("failed to open {}", reference_path.display()))?;
    ensure!(
        generated.dimensions() == reference.dimensions(),
        "LUT dimensions mismatch against {}: generated {:?}, reference {:?}",
        reference_path.display(),
        generated.dimensions(),
        reference.dimensions()
    );

    let generated = generated.to_rgb8();
    let reference = reference.to_rgb8();
    let total_error: u64 = generated
        .pixels()
        .zip(reference.pixels())
        .map(|(generated, reference)| {
            generated
                .0
                .iter()
                .zip(reference.0.iter())
                .map(|(generated, reference)| generated.abs_diff(*reference) as u64)
                .sum::<u64>()
        })
        .sum();
    let channel_count = generated.width() as f64 * generated.height() as f64 * 3.0;
    let mean_absolute_error = total_error as f64 / (channel_count * 255.0);
    ensure!(
        mean_absolute_error <= MAX_LUT_MEAN_ABSOLUTE_ERROR,
        "LUT mean absolute error against {} is too high: {:.4}",
        reference_path.display(),
        mean_absolute_error
    );
    Ok(())
}

fn default_mip_level_count(cubemap_resolution: u32) -> u32 {
    ((cubemap_resolution as f32).log2().floor() as u32).max(1)
}
