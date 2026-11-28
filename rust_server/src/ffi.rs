use anyhow::{bail, Result};
use std::ffi::{c_char, CString};
use std::os::raw::c_int;
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LlMConfig {
    pub vocab_size: c_int,
    pub d_model: c_int,
    pub n_layers: c_int,
    pub n_heads: c_int,
    pub n_kv_heads: c_int,
    pub intermediate_size: c_int,
    pub max_seq_len: c_int,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

#[repr(C)]
struct LlmModelOpaque {
    _private: [u8; 0],
}

type LlmModelHandle = *mut LlmModelOpaque;

extern "C" {
    fn llm_model_create(
        cfg: *const LlMConfig,
        out_model: *mut LlmModelHandle,
    ) -> i32;
    fn llm_model_bind_weight(
        model: LlmModelHandle,
        tensor_name: *const c_char,
        data: *const f32,
        num_elements: usize,
    ) -> i32;
    fn llm_model_finalize(model: LlmModelHandle) -> i32;
    fn llm_kv_alloc(model: LlmModelHandle, out_seq_id: *mut c_int) -> i32;
    fn llm_kv_free(model: LlmModelHandle, seq_id: c_int) -> i32;
    fn llm_forward_step(
        model: LlmModelHandle,
        seq_id: c_int,
        token_id: c_int,
        pos: c_int,
        out_logits: *mut f32,
    ) -> i32;
    fn llm_sample(
        logits: *const f32,
        vocab_size: c_int,
        temperature: f32,
        top_k: c_int,
        top_p: f32,
        seed: u64,
    ) -> c_int;
    fn llm_gpu_available() -> i32;
    fn llm_model_destroy(model: LlmModelHandle) -> i32;
}

fn check(error: i32, operation: &str) -> Result<()> {
    if error == 0 {
        Ok(())
    } else {
        bail!("{operation} failed with LLM error code {error}")
    }
}

pub struct LlmEngine {
    handle: LlmModelHandle,
    weight_storage: Vec<Vec<f32>>,
    vocab_size: c_int,
}

impl LlmEngine {
    pub fn vocab_size(&self) -> usize {
        usize::try_from(self.vocab_size).unwrap_or(0)
    }

    pub fn gpu_available(&self) -> Result<bool> {
        match unsafe { llm_gpu_available() } {
            0 => Ok(false),
            1 => Ok(true),
            code => bail!("llm_gpu_available failed with status {code}"),
        }
    }
    pub fn create(config: LlMConfig) -> Result<Self> {
        let mut handle = ptr::null_mut();
        check(unsafe { llm_model_create(&config, &mut handle) }, "llm_model_create")?;
        if handle.is_null() {
            bail!("llm_model_create returned a null model handle");
        }
        Ok(Self {
            handle,
            weight_storage: Vec::new(),
            vocab_size: config.vocab_size,
        })
    }

    pub fn finalize(&self) -> Result<()> {
        check(unsafe { llm_model_finalize(self.handle) }, "llm_model_finalize")
    }

    pub fn bind_weight(&mut self, tensor_name: &str, data: Vec<f32>) -> Result<()> {
        let name = CString::new(tensor_name)?;
        let num_elements = data.len();
        check(
            unsafe {
                llm_model_bind_weight(
                    self.handle,
                    name.as_ptr(),
                    data.as_ptr(),
                    num_elements,
                )
            },
            "llm_model_bind_weight",
        )?;
        self.weight_storage.push(data);
        Ok(())
    }

    pub fn forward_step(
        &self,
        session: &KvSession,
        token_id: c_int,
        pos: c_int,
        logits: &mut [f32],
    ) -> Result<()> {
        check(
            unsafe {
                llm_forward_step(
                    self.handle,
                    session.seq_id,
                    token_id,
                    pos,
                    logits.as_mut_ptr(),
                )
            },
            "llm_forward_step",
        )
    }

    pub fn sample(
        &self,
        logits: &[f32],
        temperature: f32,
        top_k: c_int,
        top_p: f32,
        seed: u64,
    ) -> Result<c_int> {
        let token = unsafe {
            llm_sample(
                logits.as_ptr(),
                logits.len().try_into().unwrap_or(c_int::MAX),
                temperature,
                top_k,
                top_p,
                seed,
            )
        };
        if token < 0 {
            bail!("llm_sample failed with token code {token}");
        }
        Ok(token)
    }
}

unsafe impl Send for LlmEngine {}
unsafe impl Sync for LlmEngine {}

impl Drop for LlmEngine {
    fn drop(&mut self) {
        let _ = unsafe { llm_model_destroy(self.handle) };
    }
}

pub struct KvSession {
    model: LlmModelHandle,
    seq_id: c_int,
}

impl KvSession {
    pub fn allocate(engine: &LlmEngine) -> Result<Self> {
        let mut seq_id = -1;
        check(
            unsafe { llm_kv_alloc(engine.handle, &mut seq_id) },
            "llm_kv_alloc",
        )?;
        Ok(Self {
            model: engine.handle,
            seq_id,
        })
    }
}

impl Drop for KvSession {
    fn drop(&mut self) {
        let _ = unsafe { llm_kv_free(self.model, self.seq_id) };
    }
}
