//! Minimal C ABI over the HuggingFace `tokenizers` crate, sized to what
//! P0-design §5 EncodedBatch needs. Upstream `tokenizers-cpp` only exposes ids,
//! so we keep our own bridge instead of forking it.
//!
//! Offsets are UTF-8 **byte** offsets into the input string, matching the Rust
//! API. Conversion to UTF-16 happens in C++ (`base/utf8_offset`).

use std::os::raw::c_char;
use std::ptr;
use std::slice;

use tokenizers::Tokenizer;

pub struct NtTokenizer {
    inner: Tokenizer,
}

#[repr(C)]
pub struct NtEncodeResult {
    pub ids: *mut u32,
    pub len: usize,
    /// 2 * len entries, [start, end) in UTF-8 bytes.
    pub offsets: *mut u32,
    pub word_ids: *mut i32,
    pub type_ids: *mut u32,
    pub special_mask: *mut u8,
    pub tokens_blob: *mut u8,
    pub tokens_blob_len: usize,
    /// len + 1 entries indexing into tokens_blob.
    pub token_offsets: *mut u32,
}

impl NtEncodeResult {
    fn empty() -> Self {
        NtEncodeResult {
            ids: ptr::null_mut(),
            len: 0,
            offsets: ptr::null_mut(),
            word_ids: ptr::null_mut(),
            type_ids: ptr::null_mut(),
            special_mask: ptr::null_mut(),
            tokens_blob: ptr::null_mut(),
            tokens_blob_len: 0,
            token_offsets: ptr::null_mut(),
        }
    }
}

fn leak<T>(v: Vec<T>) -> (*mut T, usize) {
    let len = v.len();
    let boxed: Box<[T]> = v.into_boxed_slice();
    (Box::into_raw(boxed) as *mut T, len)
}

unsafe fn reclaim<T>(p: *mut T, len: usize) {
    if p.is_null() {
        return;
    }
    drop(Box::from_raw(slice::from_raw_parts_mut(p, len) as *mut [T]));
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_create(json: *const u8, len: usize) -> *mut NtTokenizer {
    if json.is_null() {
        return ptr::null_mut();
    }
    let bytes = unsafe { slice::from_raw_parts(json, len) }.to_vec();
    match Tokenizer::from_bytes(bytes) {
        Ok(inner) => Box::into_raw(Box::new(NtTokenizer { inner })),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_free(t: *mut NtTokenizer) {
    if !t.is_null() {
        unsafe { drop(Box::from_raw(t)) };
    }
}

/// `max_length == 0` disables truncation.
#[no_mangle]
pub extern "C" fn nt_tokenizer_set_truncation(t: *mut NtTokenizer, max_length: usize) -> i32 {
    let Some(t) = (unsafe { t.as_mut() }) else {
        return 1;
    };
    let params = if max_length == 0 {
        None
    } else {
        Some(tokenizers::TruncationParams {
            max_length,
            ..Default::default()
        })
    };
    let mut rebuilt = t.inner.clone();
    match rebuilt.with_truncation(params) {
        Ok(_) => {
            t.inner = rebuilt;
            0
        }
        Err(_) => 2,
    }
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_encode(
    t: *const NtTokenizer,
    text: *const c_char,
    len: usize,
    add_special_tokens: i32,
    out: *mut NtEncodeResult,
) -> i32 {
    let (Some(t), Some(out)) = (unsafe { t.as_ref() }, unsafe { out.as_mut() }) else {
        return 1;
    };
    if text.is_null() && len > 0 {
        return 1;
    }
    let raw: &[u8] = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(text as *const u8, len) }
    };
    let Ok(input) = std::str::from_utf8(raw) else {
        return 3;
    };

    let Ok(encoding) = t.inner.encode(input, add_special_tokens != 0) else {
        return 4;
    };

    *out = NtEncodeResult::empty();
    let n = encoding.len();

    let mut tokens_blob: Vec<u8> = Vec::new();
    let mut token_offsets: Vec<u32> = Vec::with_capacity(n + 1);
    token_offsets.push(0);
    for tok in encoding.get_tokens() {
        tokens_blob.extend_from_slice(tok.as_bytes());
        token_offsets.push(tokens_blob.len() as u32);
    }

    let mut offsets: Vec<u32> = Vec::with_capacity(2 * n);
    for (s, e) in encoding.get_offsets() {
        offsets.push(*s as u32);
        offsets.push(*e as u32);
    }
    let word_ids: Vec<i32> = (0..n)
        .map(|i| encoding.get_word_ids().get(i).copied().flatten().map_or(-1, |w| w as i32))
        .collect();
    let type_ids: Vec<u32> = encoding.get_type_ids().to_vec();
    let special_mask: Vec<u8> = encoding.get_special_tokens_mask().iter().map(|&m| m as u8).collect();

    let ids = encoding.get_ids().to_vec();

    out.len = n;
    out.ids = leak(ids).0;
    out.offsets = leak(offsets).0;
    out.word_ids = leak(word_ids).0;
    out.type_ids = leak(type_ids).0;
    out.special_mask = leak(special_mask).0;
    let (blob_ptr, blob_len) = leak(tokens_blob);
    out.tokens_blob = blob_ptr;
    out.tokens_blob_len = blob_len;
    out.token_offsets = leak(token_offsets).0;
    0
}

#[no_mangle]
pub extern "C" fn nt_encode_result_free(r: *mut NtEncodeResult) {
    let Some(r) = (unsafe { r.as_mut() }) else {
        return;
    };
    unsafe {
        reclaim(r.ids, r.len);
        reclaim(r.offsets, r.len * 2);
        reclaim(r.word_ids, r.len);
        reclaim(r.type_ids, r.len);
        reclaim(r.special_mask, r.len);
        reclaim(r.tokens_blob, r.tokens_blob_len);
        reclaim(r.token_offsets, r.len + 1);
    }
    *r = NtEncodeResult::empty();
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_vocab_size(t: *const NtTokenizer) -> usize {
    unsafe { t.as_ref() }.map_or(0, |t| t.inner.get_vocab_size(true))
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_decode(
    t: *const NtTokenizer,
    ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
    out: *mut NtDecodeResult,
) -> i32 {
    let (Some(t), Some(out)) = (unsafe { t.as_ref() }, unsafe { out.as_mut() }) else {
        return 1;
    };
    if ids.is_null() && len > 0 {
        return 1;
    }
    let ids = if len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(ids, len) }
    };
    let Ok(text) = t.inner.decode(ids, skip_special_tokens != 0) else {
        return 4;
    };
    *out = NtDecodeResult::empty();
    let (p, l) = leak(text.into_bytes());
    out.text = p;
    out.len = l;
    0
}

#[repr(C)]
pub struct NtDecodeResult {
    pub text: *mut u8,
    pub len: usize,
}

impl NtDecodeResult {
    fn empty() -> Self {
        NtDecodeResult {
            text: ptr::null_mut(),
            len: 0,
        }
    }
}

#[no_mangle]
pub extern "C" fn nt_decode_result_free(r: *mut NtDecodeResult) {
    let Some(r) = (unsafe { r.as_mut() }) else {
        return;
    };
    unsafe { reclaim(r.text, r.len) };
    *r = NtDecodeResult::empty();
}
