use crate::ffi::{LlMConfig, LlmEngine};
use anyhow::{Context, Result};
use memmap2::Mmap;
use safetensors::tensor::{Dtype, SafeTensors};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: Option<i32>,
    pub max_position_embeddings: Option<i32>,
    pub rope_theta: Option<f32>,
    pub rms_norm_eps: Option<f32>,
}

impl ModelConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let bytes = fs::read(model_dir.join("config.json"))
            .context("failed to read model config.json")?;
        serde_json::from_slice(&bytes).context("failed to parse model config.json")
    }

    pub fn llm_config(&self) -> LlMConfig {
        LlMConfig {
            vocab_size: self.vocab_size,
            d_model: self.hidden_size,
            n_layers: self.num_hidden_layers,
            n_heads: self.num_attention_heads,
            n_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            intermediate_size: self.intermediate_size,
            max_seq_len: self.max_position_embeddings.unwrap_or(4096),
            rope_theta: self.rope_theta.unwrap_or(10000.0),
            rms_norm_eps: self.rms_norm_eps.unwrap_or(1e-6),
        }
    }
}

fn half_to_float(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as i32;
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as i32;
    if exponent == 31 {
        if fraction == 0 {
            return if sign == 0 { f32::INFINITY } else { f32::NEG_INFINITY };
        }
        return f32::NAN;
    }
    let value = if exponent == 0 {
        if fraction == 0 {
            0.0
        } else {
            2.0f32.powi(-14) * (fraction as f32 / 1024.0)
        }
    } else {
        2.0f32.powi(exponent - 15) * (1.0 + fraction as f32 / 1024.0)
    };
    if sign == 0 { value } else { -value }
}

fn bf16_to_float(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn tensor_to_f32(view: safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>> {
    let bytes = view.data();
    let data = match view.dtype() {
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| half_to_float(u16::from_le_bytes(*chunk)))
            .collect(),
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16_to_float(u16::from_le_bytes(*chunk)))
            .collect(),
        dtype => anyhow::bail!("unsupported tensor dtype: {dtype:?}"),
    };
    Ok(data)
}

pub fn load_engine(model_dir: &Path) -> Result<(LlmEngine, ModelConfig)> {
    let config = ModelConfig::from_dir(model_dir)?;
    let mut engine = LlmEngine::create(config.llm_config())?;

    let safetensor_paths = fs::read_dir(model_dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("safetensors"))
        .collect::<Vec<PathBuf>>();

    if safetensor_paths.is_empty() {
        anyhow::bail!("no .safetensors files found in {}", model_dir.display());
    }

    for path in safetensor_paths {
        let file = fs::File::open(&path)
            .with_context(|| format!("failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let tensors = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        for name in tensors.names() {
            let view = tensors.tensor(name)?;
            let data = tensor_to_f32(view)?;
            engine.bind_weight(name, data)?;
        }
    }

    engine.finalize()?;
    Ok((engine, config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_to_float_round_trip() {
        assert!((half_to_float(0x3e00) - 1.5).abs() < 1e-6);
    }
}
