use crate::ToLocalizedString;
use crate::ktx_writer::{self, KtxFormat};
use crate::sampler::{self, SampleSettings};
use anyhow::Error;
use egui::Context;
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use log::info;
use rust_i18n::t;
use serde::{Deserialize, Serialize};
use std::fmt::{self, Display, Formatter};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

const DEFAULT_OUTPUT_COUNT: usize = 3;

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Job {
    pub(crate) input_path: PathBuf,
    pub(crate) max_image_size: u32,
    pub(crate) outputs: Vec<Output>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Output {
    pub(crate) out_cubemap: OutputPath,
    pub(crate) mip_level_count: Option<u32>,
    pub(crate) cubemap_resolution: Option<u32>,
    pub(crate) target_format: TargetFormat,
    pub(crate) lod_bias: f32,
    pub(crate) filter_settings: Option<FilterSettings>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct FilterSettings {
    pub(crate) distribution: Distribution,
    pub(crate) out_lut: OutputPath,
    pub(crate) sample_count: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct OutputPath {
    pub(crate) path: PathBuf,
    pub(crate) automatic_filename: bool,
}

pub(crate) enum OutputProgress {
    NotStartedYet,
    InProgress {
        input_reencoding_status: InputReencodingStatus,
        outputs_finished: usize,
        output_count: usize,
    },
    Succeeded {
        output_count: usize,
    },
    Failed {
        which_failed: usize,
        error: OutputError,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum InputReencodingStatus {
    Loading,
    Resizing,
    Writing,
    Reencoded,
}

#[derive(Debug)]
pub(crate) enum OutputError {
    GpuInitializationFailed(String),
    GpuError(String),
    InvalidArgument(String),
    KtxError(String),
    ImageWriteError(String),
    FailedToLoadInput(String),
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, Deserialize, Serialize)]
pub(crate) enum Distribution {
    #[default]
    Lambertian,
    Ggx,
    Charlie,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, Deserialize, Serialize)]
pub(crate) enum TargetFormat {
    R8G8B8A8Unorm,
    R9G9B9E5Ufloat,
    #[default]
    R16G16B16A16Sfloat,
    R32G32B32A32Sfloat,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            max_image_size: 4096,
            outputs: (0..DEFAULT_OUTPUT_COUNT)
                .map(Output::default_for_index)
                .collect(),
        }
    }
}

impl Output {
    pub(crate) fn default_for_index(index: usize) -> Self {
        Self {
            out_cubemap: OutputPath::new(),
            mip_level_count: None,
            cubemap_resolution: None,
            target_format: TargetFormat::R16G16B16A16Sfloat,
            lod_bias: 0.0,
            filter_settings: if index == 0 {
                None
            } else {
                Some(FilterSettings::default_for_index(index))
            },
        }
    }
}

impl FilterSettings {
    pub(crate) fn default_for_index(index: usize) -> Self {
        FilterSettings {
            distribution: match index {
                2 => Distribution::Ggx,
                3 => Distribution::Charlie,
                _ => Distribution::Lambertian,
            },
            sample_count: 1024,
            out_lut: OutputPath::new(),
        }
    }
}

impl Distribution {
    pub(crate) fn produces_lut(self) -> bool {
        matches!(self, Distribution::Ggx | Distribution::Charlie)
    }
}

impl OutputPath {
    fn new() -> OutputPath {
        OutputPath {
            path: PathBuf::new(),
            automatic_filename: true,
        }
    }
}

pub(crate) fn generate(ctx: &Context, job: Job, output_progress: Arc<Mutex<OutputProgress>>) {
    let ctx = (*ctx).clone();
    let output_count = job.outputs.len();

    thread::spawn(move || {
        let input_image = match prepare_input_image(&ctx, &job, output_count, &output_progress) {
            Ok(input_image) => input_image,
            Err(error) => {
                report_output_error(&ctx, &output_progress, 0, error);
                return;
            }
        };

        for (output_index, output) in job.outputs.iter().enumerate() {
            if let Err(error) = generate_one_output(&input_image, output) {
                report_output_error(&ctx, &output_progress, output_index, error);
                return;
            }

            if output_index + 1 != output_count {
                set_output_progress(
                    &ctx,
                    &output_progress,
                    OutputProgress::InProgress {
                        input_reencoding_status: InputReencodingStatus::Reencoded,
                        outputs_finished: output_index + 1,
                        output_count,
                    },
                );
            }
        }

        set_output_progress(
            &ctx,
            &output_progress,
            OutputProgress::Succeeded { output_count },
        );
    });
}

fn prepare_input_image(
    ctx: &Context,
    job: &Job,
    output_count: usize,
    output_progress: &Mutex<OutputProgress>,
) -> Result<DynamicImage, OutputError> {
    set_input_reencoding_status(
        ctx,
        InputReencodingStatus::Loading,
        output_count,
        output_progress,
    );
    let mut input_image = load_image(&job.input_path)
        .map_err(|error| OutputError::FailedToLoadInput(error.to_string()))?;

    set_input_reencoding_status(
        ctx,
        InputReencodingStatus::Resizing,
        output_count,
        output_progress,
    );
    input_image = input_image.resize(job.max_image_size, job.max_image_size, FilterType::Lanczos3);

    set_input_reencoding_status(
        ctx,
        InputReencodingStatus::Writing,
        output_count,
        output_progress,
    );
    Ok(input_image)
}

fn set_input_reencoding_status(
    ctx: &Context,
    status: InputReencodingStatus,
    output_count: usize,
    output_progress: &Mutex<OutputProgress>,
) {
    set_output_progress(
        ctx,
        output_progress,
        OutputProgress::InProgress {
            input_reencoding_status: status,
            outputs_finished: 0,
            output_count,
        },
    );
}

fn generate_one_output(input_image: &DynamicImage, output: &Output) -> Result<(), OutputError> {
    if output.out_cubemap.path.as_os_str().is_empty() {
        return Err(OutputError::InvalidArgument(
            "output cubemap path is empty".to_owned(),
        ));
    }

    let cubemap_resolution = output
        .cubemap_resolution
        .unwrap_or_else(|| (input_image.height() / 2).max(1));
    let mip_level_count = output
        .mip_level_count
        .unwrap_or_else(|| default_mip_level_count(cubemap_resolution));
    let sample_input = sampler::rgba32f_from_image(input_image);
    let sample_count = output
        .filter_settings
        .as_ref()
        .map(|filter_settings| filter_settings.sample_count)
        .unwrap_or(1);

    let settings = SampleSettings {
        cubemap_resolution,
        mip_level_count,
        sample_count,
        distribution: output
            .filter_settings
            .as_ref()
            .map(|filter_settings| filter_settings.distribution),
        lod_bias: output.lod_bias,
    };

    info!(
        "Generating {:?} cubemap at {}px with {} mip level(s)",
        settings.distribution, cubemap_resolution, mip_level_count
    );

    let result = sampler::sample(&sample_input, &settings).map_err(|error| {
        let message = error.to_string();
        if message.contains("adapter") || message.contains("device") {
            OutputError::GpuInitializationFailed(message)
        } else {
            OutputError::GpuError(message)
        }
    })?;

    ktx_writer::write_cubemap(
        &output.out_cubemap.path,
        output.target_format.ktx_format(),
        &result.mips,
    )
    .map_err(|error| OutputError::KtxError(error.to_string()))?;

    if let Some(filter_settings) = output
        .filter_settings
        .as_ref()
        .filter(|filter_settings| filter_settings.distribution.produces_lut())
    {
        let lut = result
            .lut
            .ok_or_else(|| OutputError::GpuError("GPU sampler did not produce a LUT".to_owned()))?;
        lut.save(&filter_settings.out_lut.path)
            .map_err(|error| OutputError::ImageWriteError(error.to_string()))?;
    }

    Ok(())
}

fn default_mip_level_count(cubemap_resolution: u32) -> u32 {
    ((cubemap_resolution as f32).log2().floor() as u32).max(1)
}

fn report_output_error(
    ctx: &Context,
    output_progress: &Mutex<OutputProgress>,
    output_index: usize,
    output_error: OutputError,
) {
    set_output_progress(
        ctx,
        output_progress,
        OutputProgress::Failed {
            which_failed: output_index,
            error: output_error,
        },
    );
}

fn set_output_progress(
    ctx: &Context,
    output_progress_slot: &Mutex<OutputProgress>,
    output_progress: OutputProgress,
) {
    *output_progress_slot.lock().unwrap() = output_progress;
    ctx.request_repaint();
}

pub(crate) fn load_image(path: &PathBuf) -> Result<DynamicImage, Error> {
    let file = File::open(path)?;
    let reader = ImageReader::new(BufReader::new(file)).with_guessed_format()?;
    Ok(reader.decode()?)
}

impl TargetFormat {
    fn ktx_format(self) -> KtxFormat {
        match self {
            TargetFormat::R8G8B8A8Unorm => KtxFormat::R8G8B8A8Unorm,
            TargetFormat::R9G9B9E5Ufloat => KtxFormat::R9G9B9E5Ufloat,
            TargetFormat::R16G16B16A16Sfloat => KtxFormat::R16G16B16A16Sfloat,
            TargetFormat::R32G32B32A32Sfloat => KtxFormat::R32G32B32A32Sfloat,
        }
    }
}

impl Display for OutputError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.to_localized_string())
    }
}

impl ToLocalizedString for OutputError {
    fn to_localized_string(&self) -> String {
        match self {
            OutputError::GpuInitializationFailed(error) => {
                format!(
                    "{}: {error}",
                    t!("output.error.vulkan.initialization.failed")
                )
            }
            OutputError::GpuError(error) => {
                format!("{}: {error}", t!("output.error.vulkan.error"))
            }
            OutputError::InvalidArgument(error) => {
                format!("{}: {error}", t!("output.error.invalid.argument"))
            }
            OutputError::KtxError(error) => {
                format!("{}: {error}", t!("output.error.ktx.error"))
            }
            OutputError::ImageWriteError(error) => {
                format!("{}: {error}", t!("output.error.ktx.error"))
            }
            OutputError::FailedToLoadInput(error) => {
                t!("output.error.failed.to.load.input", error = error).into_owned()
            }
        }
    }
}

impl ToLocalizedString for Option<Distribution> {
    fn to_localized_string(&self) -> String {
        match *self {
            None => t!("output.distribution.none").into_owned(),
            Some(Distribution::Lambertian) => t!("output.distribution.lambertian").into_owned(),
            Some(Distribution::Ggx) => t!("output.distribution.ggx").into_owned(),
            Some(Distribution::Charlie) => t!("output.distribution.charlie").into_owned(),
        }
    }
}

impl ToLocalizedString for TargetFormat {
    fn to_localized_string(&self) -> String {
        match *self {
            TargetFormat::R8G8B8A8Unorm => t!("output.target.format.8").into_owned(),
            TargetFormat::R9G9B9E5Ufloat => t!("output.target.format.9995").into_owned(),
            TargetFormat::R16G16B16A16Sfloat => t!("output.target.format.16").into_owned(),
            TargetFormat::R32G32B32A32Sfloat => t!("output.target.format.32").into_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mip_count_matches_legacy_behavior() {
        assert_eq!(default_mip_level_count(1), 1);
        assert_eq!(default_mip_level_count(2), 1);
        assert_eq!(default_mip_level_count(4), 2);
        assert_eq!(default_mip_level_count(1024), 10);
    }
}
