//! Minimal C ABI over the HuggingFace `tokenizers` crate, sized to what
//! P0-design §5 EncodedBatch needs, plus the P1 pair surface
//! (dev/P1-extend.md §3.2–§3.6, §4).
//!
//! Offsets are UTF-8 **byte** offsets into the input string, matching the Rust
//! API. Conversion to UTF-16 happens in C++ (`base/utf8_offset`).
//!
//! ABI version 2 adds `nt_tokenizer_abi_version`, `nt_tokenizer_set_truncation_v2`
//! and the pair entry points. Bumping the version means header macro
//! `NITRO_TOKENIZER_ABI_EXPECTED` and this constant must move together, and the
//! prebuilt libraries must be rebuilt.

use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

/// Non-zero fallbacks returned when a Rust panic escapes the inner body and is
/// caught at the extern "C" boundary. The C side maps any non-zero / null to a
/// failure; the rule is that a panic never unwinds across the FFI.
const PANIC_TRUNCATION: i32 = 2;
const PANIC_ENCODE: i32 = 4;
/// The encoder's output arrays disagree with each other on length: an internal
/// layout/contract mismatch, not caller input. Kept separate from the range code
/// so the C side does not report it as "input too long".
const LAYOUT_MISMATCH: i32 = 6;

/// Must stay in sync with `NITRO_TOKENIZER_ABI_EXPECTED` in
/// `cpp/tokenizer/nitro_tokenizers_abi.h`.
const ABI_VERSION: u32 = 2;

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

#[repr(C)]
#[derive(Default)]
pub struct NtEncodePairResult {
    pub ids: *mut u32,
    pub len: usize,
    /// 2 * len entries, [start, end) relative to the token's own input.
    pub offsets: *mut u32,
    /// word ids normalised per side (see §4.2); -1 for non-word tokens.
    pub word_ids: *mut i32,
    pub type_ids: *mut u32,
    /// 0 = A, 1 = B, -1 = special.
    pub sequence_ids: *mut i8,
    pub special_mask: *mut u8,
    pub tokens_blob: *mut u8,
    pub tokens_blob_len: usize,
    pub token_offsets: *mut u32,
}

impl NtEncodePairResult {
    fn empty() -> Self {
        NtEncodePairResult::default()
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
    drop(Box::from_raw(slice::from_raw_parts_mut(p, len)));
}

/// Shared truncation implementation for the v1 and v2 entry points.
fn set_truncation(t: *mut NtTokenizer, max_length: usize, strategy: TruncationStrategy) -> i32 {
    let Some(t) = (unsafe { t.as_mut() }) else {
        return 1;
    };
    let params = if max_length == 0 {
        None
    } else {
        Some(TruncationParams {
            max_length,
            strategy,
            ..Default::default()
        })
    };
    match t.inner.with_truncation(params) {
        Ok(_) => 0,
        Err(_) => 2,
    }
}

/// Loose pre-check for the BPE merge build that upstream panics on instead of
/// erroring: the merge buffer is sized to the longest vocab key, and the
/// `continuing_subword_prefix` length is stripped from the right token. A
/// merge whose pair concatenates beyond that length slices out of bounds
/// before the out-of-vocabulary check; a right token shorter than the prefix
/// underflows that subtraction, and a split inside a multi-byte character
/// feeds an invalid UTF-8 slice to the unsafe from_utf8 call. The length,
/// underflow and boundary guards run before any vocab-member decision. We do
/// not verify the prefix content matches the token; that is left to upstream.
/// Anything we cannot parse clearly is left to the upstream decoder, which
/// rejects it with an ordinary error.
fn bpe_merge_layout_safe(bytes: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return true;
    };
    let Some(model) = value.get("model") else {
        return true;
    };
    if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
        return true;
    }
    let Some(vocab) = model.get("vocab").and_then(|v| v.as_object()) else {
        return true;
    };
    let max_len = vocab.keys().map(|k| k.len()).max().unwrap_or(0);
    let prefix_len = model
        .get("continuing_subword_prefix")
        .and_then(|p| p.as_str())
        .map(|p| p.len())
        .unwrap_or(0);
    let Some(merges) = model.get("merges").and_then(|m| m.as_array()) else {
        return true;
    };
    for m in merges {
        let pair: Option<(&str, &str)> = match m {
            serde_json::Value::Array(t) if t.len() == 2 => match (t[0].as_str(), t[1].as_str()) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            },
            serde_json::Value::String(s) => {
                let parts: Vec<&str> = s.split(' ').collect();
                if parts.len() == 2 {
                    Some((parts[0], parts[1]))
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some((a, b)) = pair else { continue };
        // The upstream slice at prefix_len must not underflow and must land on
        // a UTF-8 char boundary; we do not verify the prefix content matches.
        if b.len() < prefix_len || !b.is_char_boundary(prefix_len) {
            return false;
        }
        let b_len = b.len() - prefix_len;
        let Some(merge_len) = a.len().checked_add(b_len) else {
            return false;
        };
        if a.len() > max_len || merge_len > max_len {
            return false;
        }
        // Out-of-vocabulary members are left to the upstream deserializer;
        // skip this pair but keep scanning the rest of the merges.
        if !vocab.contains_key(a) || !vocab.contains_key(b) {
            continue;
        }
    }
    true
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_create(json: *const u8, len: usize) -> *mut NtTokenizer {
    match catch_unwind(AssertUnwindSafe(|| {
        if json.is_null() {
            return ptr::null_mut();
        }
        if len > u32::MAX as usize {
            return ptr::null_mut();
        }
        let bytes = unsafe { slice::from_raw_parts(json, len) };
        if !bpe_merge_layout_safe(bytes) {
            return ptr::null_mut();
        }
        match Tokenizer::from_bytes(bytes) {
            // A `tokenizer.json` saved by `save_pretrained` after any `set_format`
            // call carries that call's padding and truncation. Honouring them here
            // would be the worst option: padding invents tokens nobody asked for
            // (a `Fixed: 128` turns a 10-token sentence into 128, the attention mask
            // the caller builds from the real text no longer matches, and the engine
            // rejects the sentence as too long while the caller did nothing wrong),
            // and a baked-in truncation silently shortens the input before our own
            // budget sees it. Both are training-time conveniences; this package
            // decides them through `nt_tokenizer_set_truncation`, and never pads.
            Ok(mut inner) => {
                let _ = inner.with_padding(None);
                let _ = inner.with_truncation(None);
                Box::into_raw(Box::new(NtTokenizer { inner }))
            }
            Err(_) => ptr::null_mut(),
        }
    })) {
        Ok(handle) => handle,
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_free(t: *mut NtTokenizer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !t.is_null() {
            unsafe { drop(Box::from_raw(t)) };
        }
    }));
}

/// Returns the ABI version this binary was built for. The C++ adapter links
/// against this symbol, so a stale prebuilt library fails at build time, and
/// compares it against its own macro at load time.
#[no_mangle]
pub extern "C" fn nt_tokenizer_abi_version() -> u32 {
    ABI_VERSION
}

/// `max_length == 0` disables truncation.
#[no_mangle]
pub extern "C" fn nt_tokenizer_set_truncation(t: *mut NtTokenizer, max_length: usize) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        set_truncation(t, max_length, TruncationStrategy::LongestFirst)
    })) {
        Ok(rc) => rc,
        Err(_) => PANIC_TRUNCATION,
    }
}

/// `strategy`: 0 = longest_first, 1 = only_second. Any other value is rejected
/// so a mismatched enum never silently truncates the wrong side.
#[no_mangle]
pub extern "C" fn nt_tokenizer_set_truncation_v2(
    t: *mut NtTokenizer,
    max_length: usize,
    strategy: i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        let strategy = match strategy {
            0 => TruncationStrategy::LongestFirst,
            1 => TruncationStrategy::OnlySecond,
            _ => return 1,
        };
        set_truncation(t, max_length, strategy)
    })) {
        Ok(rc) => rc,
        Err(_) => PANIC_TRUNCATION,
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
    match catch_unwind(AssertUnwindSafe(|| {
        let Some(out) = (unsafe { out.as_mut() }) else {
            return 1;
        };
        // Every failure path returns a struct the caller may free safely; zero
        // it up front so no early return leaves a stale/garbage pointer behind.
        *out = NtEncodeResult::empty();
        let Some(t) = (unsafe { t.as_ref() }) else {
            return 1;
        };
        if text.is_null() && len > 0 {
            return 1;
        }
        if len > u32::MAX as usize {
            return 5;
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

        let n = encoding.len();
        if n > (isize::MAX as usize) / 8 || n > u32::MAX as usize {
            return 5;
        }

        let estimated_blob: usize = encoding.get_tokens().iter().map(|t| t.len()).sum();
        let mut tokens_blob: Vec<u8> = Vec::with_capacity(estimated_blob);
        let mut token_offsets: Vec<u32> = Vec::with_capacity(n + 1);
        token_offsets.push(0);
        for tok in encoding.get_tokens() {
            tokens_blob.extend_from_slice(tok.as_bytes());
            token_offsets.push(tokens_blob.len() as u32);
        }
        if tokens_blob.len() > u32::MAX as usize {
            return 5;
        }

        let mut offsets: Vec<u32> = Vec::with_capacity(2 * n);
        for (s, e) in encoding.get_offsets() {
            offsets.push(*s as u32);
            offsets.push(*e as u32);
        }
        // Per-token offset bounds: a normal token must stay inside its own
        // input, mirroring the pair path's side check.
        for i in 0..n {
            let start = offsets[i * 2] as usize;
            let end = offsets[i * 2 + 1] as usize;
            if start > end || end > len {
                return LAYOUT_MISMATCH;
            }
        }
        let word_ids: Vec<i32> = (0..n)
            .map(|i| encoding.get_word_ids().get(i).copied().flatten().map_or(-1, |w| w as i32))
            .collect();
        let type_ids: Vec<u32> = encoding.get_type_ids().to_vec();
        let special_mask: Vec<u8> =
            encoding.get_special_tokens_mask().iter().map(|&m| m as u8).collect();

        let ids = encoding.get_ids().to_vec();

        // The free path rebuilds each array's layout from `n` (offsets 2n,
        // token_offsets n+1); a shorter crate-side array would be freed with a
        // wrong length. Refuse the encode before leaking if any shape drifts,
        // so `out` stays empty and every pointer is null on free.
        if ids.len() != n || offsets.len() != 2 * n || word_ids.len() != n ||
            type_ids.len() != n || special_mask.len() != n || token_offsets.len() != n + 1
        {
            return LAYOUT_MISMATCH;
        }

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
    })) {
        Ok(rc) => rc,
        Err(_) => PANIC_ENCODE,
    }
}

/// Normalises `word_ids` per dev/P1-extend.md §4.2. The only accepted shapes are
/// "both sides start at 0" (independent numbering) and "A starts at 0, B starts
/// at A's max + 1" (continuous numbering, B shifted down by its first id).
/// Anything else is a contract violation, not something to paper over.
fn normalise_word_ids(word_ids: &mut [i32], sequence_ids: &[i8]) -> Result<(), i32> {
    let mut first_a: Option<i32> = None;
    let mut last_a: Option<i32> = None;
    let mut first_b: Option<i32> = None;
    // Most recent non-negative word id per side (0 = A, 1 = B).
    let mut last: [Option<i32>; 2] = [None, None];

    for (i, w) in word_ids.iter().enumerate() {
        if *w < 0 {
            continue;
        }
        let side = sequence_ids[i];
        if side < 0 {
            continue;
        }
        let side = side as usize;
        // Non-decreasing within one side.
        if let Some(prev) = last[side] {
            if prev > *w {
                return Err(4);
            }
        }
        last[side] = Some(*w);
        if side == 0 {
            if first_a.is_none() {
                first_a = Some(*w);
            }
            last_a = Some(*w);
        } else if first_b.is_none() {
            first_b = Some(*w);
        }
    }

    match (first_a, first_b) {
        (Some(a), Some(b)) => {
            if a == 0 && b == 0 {
                Ok(())
            } else if a == 0 && last_a.map_or(false, |max_a| b == max_a + 1) {
                for (i, w) in word_ids.iter_mut().enumerate() {
                    if sequence_ids[i] == 1 && *w >= 0 {
                        *w -= b;
                    }
                }
                Ok(())
            } else {
                Err(4)
            }
        }
        // Only one side has words: that side must start at 0.
        (Some(a), None) => if a == 0 { Ok(()) } else { Err(4) },
        (None, Some(b)) => if b == 0 { Ok(()) } else { Err(4) },
        (None, None) => Ok(()),
    }
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_encode_pair(
    t: *const NtTokenizer,
    text_a: *const c_char,
    len_a: usize,
    text_b: *const c_char,
    len_b: usize,
    add_special_tokens: i32,
    out: *mut NtEncodePairResult,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return 1;
    };
    // §3.6: out is zeroed on entry so every failure path returns a struct the
    // caller may free safely, and only a fully built result is assigned below.
    *out = NtEncodePairResult::empty();
    let Some(t) = (unsafe { t.as_ref() }) else {
        return 1;
    };
    if (text_a.is_null() && len_a > 0) || (text_b.is_null() && len_b > 0) {
        return 1;
    }
    if len_a > u32::MAX as usize || len_b > u32::MAX as usize {
        return 5;
    }
    let a: &[u8] = if len_a == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(text_a as *const u8, len_a) }
    };
    let b: &[u8] = if len_b == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(text_b as *const u8, len_b) }
    };
    let (Ok(a), Ok(b)) = (std::str::from_utf8(a), std::str::from_utf8(b)) else {
        return 3;
    };

    let Ok(encoding) = t.inner.encode((a, b), add_special_tokens != 0) else {
        return 4;
    };

    let n = encoding.len();
    // Every array below costs at most 8 bytes per token; keep the allocation
    // sizes far away from overflow.
    if n > (isize::MAX as usize) / 8 {
        return 5;
    }
    if n > u32::MAX as usize {
        return 5;
    }

    let estimated_blob: usize = encoding.get_tokens().iter().map(|t| t.len()).sum();
    let mut tokens_blob: Vec<u8> = Vec::with_capacity(estimated_blob);
    let mut token_offsets: Vec<u32> = Vec::with_capacity(n + 1);
    token_offsets.push(0);
    for tok in encoding.get_tokens() {
        tokens_blob.extend_from_slice(tok.as_bytes());
        token_offsets.push(tokens_blob.len() as u32);
    }
    if tokens_blob.len() > u32::MAX as usize {
        return 5;
    }

    let mut offsets: Vec<u32> = Vec::with_capacity(2 * n);
    for (s, e) in encoding.get_offsets() {
        offsets.push(*s as u32);
        offsets.push(*e as u32);
    }

    let mut sequence_ids: Vec<i8> = encoding
        .get_sequence_ids()
        .into_iter()
        .map(|s| match s {
            Some(0) => 0,
            Some(1) => 1,
            _ => -1,
        })
        .collect();
    let special_mask: Vec<u8> = encoding
        .get_special_tokens_mask()
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            if m != 0 {
                sequence_ids[i] = -1;
            }
            m as u8
        })
        .collect();

    let mut word_ids: Vec<i32> = (0..n)
        .map(|i| encoding.get_word_ids().get(i).copied().flatten().map_or(-1, |w| w as i32))
        .collect();
    if normalise_word_ids(&mut word_ids, &sequence_ids).is_err() {
        return 4;
    }

    // Per-side offset bounds: a normal token must stay inside its own input.
    for i in 0..n {
        if sequence_ids[i] < 0 {
            continue;
        }
        let start = offsets[i * 2] as usize;
        let end = offsets[i * 2 + 1] as usize;
        let limit = if sequence_ids[i] == 0 { len_a } else { len_b };
        if start > end || end > limit {
            // §4.1: a token that escapes its own input means the pair template
            // and the tokenizer disagree, which is the same class as §4.3 code 4.
            return 4;
        }
    }

    if n == 0 {
        return 0;
    }
    let ids = encoding.get_ids().to_vec();
    let type_ids = encoding.get_type_ids().to_vec();
    // Free rebuilds each array's layout from `n`; verify shapes before leaking.
    if ids.len() != n || offsets.len() != 2 * n || word_ids.len() != n || type_ids.len() != n ||
        sequence_ids.len() != n || special_mask.len() != n || token_offsets.len() != n + 1
    {
        return LAYOUT_MISMATCH;
    }
    out.len = n;
    out.ids = leak(ids).0;
    out.offsets = leak(offsets).0;
    out.word_ids = leak(word_ids).0;
    out.type_ids = leak(type_ids).0;
    out.sequence_ids = leak(sequence_ids).0;
    out.special_mask = leak(special_mask).0;
    let (blob_ptr, blob_len) = leak(tokens_blob);
    out.tokens_blob = blob_ptr;
    out.tokens_blob_len = blob_len;
    out.token_offsets = leak(token_offsets).0;
    0
    })) {
        Ok(rc) => rc,
        Err(_) => PANIC_ENCODE,
    }
}

#[no_mangle]
pub extern "C" fn nt_encode_pair_result_free(r: *mut NtEncodePairResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = (unsafe { r.as_mut() }) else {
            return;
        };
        unsafe {
            reclaim(r.ids, r.len);
            reclaim(r.offsets, r.len * 2);
            reclaim(r.word_ids, r.len);
            reclaim(r.type_ids, r.len);
            reclaim(r.sequence_ids, r.len);
            reclaim(r.special_mask, r.len);
            reclaim(r.tokens_blob, r.tokens_blob_len);
            reclaim(r.token_offsets, r.len + 1);
        }
        *r = NtEncodePairResult::empty();
    }));
}

#[no_mangle]
pub extern "C" fn nt_encode_result_free(r: *mut NtEncodeResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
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
    }));
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_vocab_size(t: *const NtTokenizer) -> usize {
    match catch_unwind(AssertUnwindSafe(|| unsafe { t.as_ref() }.map_or(0, |t| t.inner.get_vocab_size(true))))
    {
        Ok(size) => size,
        Err(_) => 0,
    }
}

#[no_mangle]
pub extern "C" fn nt_tokenizer_decode(
    t: *const NtTokenizer,
    ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
    out: *mut NtDecodeResult,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        let Some(out) = (unsafe { out.as_mut() }) else {
            return 1;
        };
        // Every failure path returns a struct the caller may free safely; zero
        // it up front so no early return leaves a stale/garbage pointer behind.
        *out = NtDecodeResult::empty();
        let Some(t) = (unsafe { t.as_ref() }) else {
            return 1;
        };
        if ids.is_null() && len > 0 {
            return 1;
        }
        if len > u32::MAX as usize {
            return 5;
        }
        let ids = if len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(ids, len) }
        };
        let Ok(text) = t.inner.decode(ids, skip_special_tokens != 0) else {
            return 4;
        };
        let (p, l) = leak(text.into_bytes());
        out.text = p;
        out.len = l;
        0
    })) {
        Ok(rc) => rc,
        Err(_) => PANIC_ENCODE,
    }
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
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(r) = (unsafe { r.as_mut() }) else {
            return;
        };
        unsafe { reclaim(r.text, r.len) };
        *r = NtDecodeResult::empty();
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    const BERT: &[u8] = include_bytes!("../../../tests/fixtures/bert_ner/tokenizer.json");

    fn create() -> *mut NtTokenizer {
        let handle = nt_tokenizer_create(BERT.as_ptr(), BERT.len());
        assert!(!handle.is_null());
        handle
    }

    fn encode_pair(handle: *mut NtTokenizer, a: &str, b: &str) -> NtEncodePairResult {
        let mut out = NtEncodePairResult::empty();
        let code = nt_tokenizer_encode_pair(
            handle,
            a.as_ptr() as *const c_char,
            a.len(),
            b.as_ptr() as *const c_char,
            b.len(),
            1,
            &mut out,
        );
        assert_eq!(code, 0, "encode_pair failed with {code}");
        out
    }

    fn word_ids(out: &NtEncodePairResult) -> Vec<i32> {
        unsafe { slice::from_raw_parts(out.word_ids, out.len) }.to_vec()
    }

    fn sequence_ids(out: &NtEncodePairResult) -> Vec<i8> {
        unsafe { slice::from_raw_parts(out.sequence_ids, out.len) }.to_vec()
    }

    #[test]
    fn abi_version_is_two() {
        assert_eq!(nt_tokenizer_abi_version(), 2);
    }

    #[test]
    fn pair_layout_and_word_ids() {
        let handle = create();
        let mut out = encode_pair(handle, "Dr. Smith arrived.", "john@example.com is the contact.");

        let seq = sequence_ids(&out);
        let words = word_ids(&out);
        assert!(seq.iter().any(|s| *s == 0), "A side missing");
        assert!(seq.iter().any(|s| *s == 1), "B side missing");
        assert_eq!(seq.first().copied(), Some(-1), "template must start with special");
        assert_eq!(seq.last().copied(), Some(-1), "template must end with special");

        for (i, side) in seq.iter().enumerate() {
            if *side >= 0 {
                assert!(words[i] >= 0, "word token {i} has no word id");
            }
        }
        let first_a = seq.iter().zip(words.iter()).find(|(s, _)| **s == 0).map(|(_, w)| *w).unwrap();
        let first_b = seq.iter().zip(words.iter()).find(|(s, _)| **s == 1).map(|(_, w)| *w).unwrap();
        assert_eq!(first_a, 0, "A side must start at word 0");
        assert_eq!(first_b, 0, "B side must be normalised to word 0");

        let type_ids = unsafe { slice::from_raw_parts(out.type_ids, out.len).to_vec() };
        let b_type = seq.iter().position(|s| *s == 1).unwrap();
        assert_eq!(type_ids[b_type], 1, "BERT pair must tag B with type id 1");

        nt_encode_pair_result_free(&mut out);
        assert!(out.ids.is_null() && out.len == 0, "free must zero the struct");
        nt_tokenizer_free(handle);
    }

    #[test]
    fn only_second_truncation_keeps_a_side() {
        let handle = create();
        assert_eq!(nt_tokenizer_set_truncation_v2(handle, 12, 1), 0);
        let mut out = encode_pair(handle, "Dr. Smith arrived.", &"lorem ipsum dolor sit amet ".repeat(6));

        assert!(out.len <= 12, "pair must respect the budget, got {}", out.len);
        let seq = sequence_ids(&out);
        assert!(seq.iter().any(|s| *s == 0), "only_second must not drop A tokens");
        assert_eq!(seq.last().copied(), Some(-1), "closing special must survive");

        nt_encode_pair_result_free(&mut out);
        nt_tokenizer_free(handle);
    }

    #[test]
    fn empty_sides_still_normalise_per_side() {
        let handle = create();
        let mut empty_a = encode_pair(handle, "", "john@example.com is the contact.");
        let seq = sequence_ids(&empty_a);
        assert!(!seq.iter().any(|s| *s == 0), "empty A must not yield A tokens");
        let first_b = seq
            .iter()
            .zip(word_ids(&empty_a).iter())
            .find(|(s, _)| **s == 1)
            .map(|(_, w)| *w)
            .expect("B must be tokenised");
        assert_eq!(first_b, 0, "single live side must start at word 0");
        nt_encode_pair_result_free(&mut empty_a);

        let mut both_empty = encode_pair(handle, "", "");
        assert!(both_empty.len > 0, "template specials must survive");
        assert!(
            word_ids(&both_empty).iter().all(|w| *w == -1),
            "both sides empty means every token is a special"
        );
        nt_encode_pair_result_free(&mut both_empty);
        nt_tokenizer_free(handle);
    }

    #[test]
    fn invalid_strategy_and_unknown_handle() {
        let handle = create();
        assert_eq!(nt_tokenizer_set_truncation_v2(handle, 8, 7), 1);
        assert_eq!(nt_tokenizer_set_truncation_v2(ptr::null_mut(), 8, 0), 1);

        let mut out = NtEncodePairResult::empty();
        assert_eq!(
            nt_tokenizer_encode_pair(
                ptr::null(),
                b"a".as_ptr() as *const c_char,
                1,
                b"b".as_ptr() as *const c_char,
                1,
                1,
                &mut out,
            ),
            1,
        );
        nt_tokenizer_free(handle);
    }

    /// A `tokenizer.json` with `padding: Fixed` and a `truncation` block, the
    /// shape `save_pretrained` writes after any `set_format` call. Found on a
    /// real GEC checkpoint: the 10-token sentence came back as 128 ids and the
    /// rewriter rejected it as over budget with no guilty party in sight.
    const PADDED: &str = r#"{
      "version": "1.0",
      "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
      "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null,
                  "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
      "added_tokens": [{"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": false, "special": true}],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {"type": "WordLevel", "vocab": {"[PAD]": 0, "hello": 1, "world": 2, "again": 3},
                "unk_token": "[PAD]"}
    }"#;

    #[test]
    fn baked_in_padding_and_truncation_are_ignored() {
        let handle = nt_tokenizer_create(PADDED.as_ptr(), PADDED.len());
        assert!(!handle.is_null());

        let text = "hello world again";
        let mut out = NtEncodeResult::empty();
        assert_eq!(
            nt_tokenizer_encode(handle, text.as_ptr() as *const c_char, text.len(), 0, &mut out),
            0,
        );
        // Three real tokens: no 8-wide padding, and the file's max_length 3 did
        // not shorten the input behind the caller's back.
        assert_eq!(out.len, 3);
        let ids = unsafe { slice::from_raw_parts(out.ids, out.len).to_vec() };
        assert_eq!(ids, vec![1, 2, 3]);
        nt_encode_result_free(&mut out);

        // Truncation is still available - through the API that owns it.
        assert_eq!(nt_tokenizer_set_truncation(handle, 2), 0);
        let mut truncated = NtEncodeResult::empty();
        assert_eq!(
            nt_tokenizer_encode(handle, text.as_ptr() as *const c_char, text.len(), 0, &mut truncated),
            0,
        );
        assert_eq!(truncated.len, 2);
        nt_encode_result_free(&mut truncated);

        nt_tokenizer_free(handle);
    }

    fn encode_is_empty(out: &NtEncodeResult) -> bool {
        out.len == 0
            && out.ids.is_null()
            && out.offsets.is_null()
            && out.word_ids.is_null()
            && out.type_ids.is_null()
            && out.special_mask.is_null()
            && out.tokens_blob.is_null()
            && out.tokens_blob_len == 0
            && out.token_offsets.is_null()
    }

    fn pair_is_empty(out: &NtEncodePairResult) -> bool {
        out.len == 0
            && out.ids.is_null()
            && out.offsets.is_null()
            && out.word_ids.is_null()
            && out.type_ids.is_null()
            && out.sequence_ids.is_null()
            && out.special_mask.is_null()
            && out.tokens_blob.is_null()
            && out.tokens_blob_len == 0
            && out.token_offsets.is_null()
    }

    /// Fill the struct with non-null sentinel pointers so the test proves the
    /// entry clears stale caller state, not that it merely left its own zero init
    /// untouched. These sentinels are never freed on the rejection path.
    fn prefill_encode(out: &mut NtEncodeResult) {
        out.ids = 0x1 as *mut u32;
        out.len = 1;
    }

    fn prefill_pair(out: &mut NtEncodePairResult) {
        out.ids = 0x1 as *mut u32;
        out.len = 1;
    }

    fn decode_is_empty(out: &NtDecodeResult) -> bool {
        out.len == 0 && out.text.is_null()
    }

    fn prefill_decode(out: &mut NtDecodeResult) {
        out.text = 0x1 as *mut u8;
        out.len = 1;
    }

    /// A rejection (overflow guard, bad UTF-8) must leave the output struct
    /// empty: no partially allocated pointer that the caller would later free.
    #[test]
    fn rejection_leaves_output_empty() {
        let handle = create();

        // Null handle (code 1) still zeros the resolved output struct.
        let mut bad_handle = NtEncodeResult::empty();
        prefill_encode(&mut bad_handle);
        let code = nt_tokenizer_encode(
            ptr::null(),
            b"x".as_ptr() as *const c_char,
            1,
            1,
            &mut bad_handle,
        );
        assert_eq!(code, 1, "null tokenizer handle is rejected");
        assert!(encode_is_empty(&bad_handle), "null handle leaves encode output empty");

        // Length overflow (code 5) is checked before any result allocation.
        let huge = u32::MAX as usize + 1;
        let mut out = NtEncodeResult::empty();
        prefill_encode(&mut out);
        let code = nt_tokenizer_encode(handle, b"x".as_ptr() as *const c_char, huge, 1, &mut out);
        assert_eq!(code, 5, "oversized input length is rejected");
        assert!(encode_is_empty(&out), "encode overflow leaves the result empty");

        let mut pair = NtEncodePairResult::empty();
        prefill_pair(&mut pair);
        let code = nt_tokenizer_encode_pair(
            handle,
            b"a".as_ptr() as *const c_char,
            huge,
            b"b".as_ptr() as *const c_char,
            1,
            1,
            &mut pair,
        );
        assert_eq!(code, 5, "pair oversized input length is rejected");
        assert!(pair_is_empty(&pair), "pair overflow leaves the result empty");

        // Invalid UTF-8 (code 3) likewise allocates nothing in the result.
        let bad: &[u8] = &[0xff, 0xfe];
        let mut out_bad = NtEncodeResult::empty();
        prefill_encode(&mut out_bad);
        let code = nt_tokenizer_encode(handle, bad.as_ptr() as *const c_char, bad.len(), 1, &mut out_bad);
        assert_eq!(code, 3, "invalid UTF-8 is rejected");
        assert!(encode_is_empty(&out_bad), "invalid UTF-8 leaves the result empty");

        nt_tokenizer_free(handle);
    }

    /// Decode rejection paths mirror encode/pair: a null handle or a null id
    /// slice with a non-zero length must leave the output struct empty, with a
    /// prefilled sentinel proving the entry cleared stale caller state.
    ///
    /// Note: the tokenizers crate drops unknown ids via `filter_map` instead of
    /// erroring, so code 4 is reserved for a decoder-internal failure that normal
    /// public inputs cannot trigger.
    #[test]
    fn decode_rejection_leaves_output_empty() {
        let handle = create();

        // Null handle (code 1) still zeros the resolved output struct.
        let mut bad_handle = NtDecodeResult::empty();
        prefill_decode(&mut bad_handle);
        let code = nt_tokenizer_decode(ptr::null(), [].as_ptr(), 0, 0, &mut bad_handle);
        assert_eq!(code, 1, "null tokenizer handle is rejected");
        assert!(decode_is_empty(&bad_handle), "null handle leaves decode output empty");

        // Null id slice with a declared length (code 1) allocates nothing.
        let mut bad_slice = NtDecodeResult::empty();
        prefill_decode(&mut bad_slice);
        let code = nt_tokenizer_decode(handle, ptr::null(), 3, 0, &mut bad_slice);
        assert_eq!(code, 1, "null ids with non-zero length are rejected");
        assert!(decode_is_empty(&bad_slice), "null ids leave decode output empty");

        nt_tokenizer_free(handle);
    }

    /// The extern "C" entries wrap their body in catch_unwind: a Rust panic must
    /// be contained at the boundary and reported as a failure, never unwound into
    /// the C/ObjC caller. This mirrors that wrapping; if `panic = "abort"` were
    /// restored, catch_unwind could no longer catch and this test would abort.
    #[test]
    fn ffi_boundary_contains_panic() {
        let result = catch_unwind(AssertUnwindSafe(|| -> i32 { panic!("boundary probe") }));
        assert!(result.is_err(), "a panic is caught at the FFI boundary");
        assert_eq!(result.unwrap_err().downcast_ref::<&str>().copied(), Some("boundary probe"));
    }

    /// Malformed or hostile tokenizer.json blobs must never reach the caller as
    /// a live handle. Type/shape errors are rejected by the upstream
    /// deserializer; the two merge-overflow variants below are caught by the
    /// BPE layout pre-check before the upstream build, which otherwise panics
    /// (its merge buffer is sized by the longest vocab key). Every case still
    /// resolves to a null handle instead of unwinding into C.
    #[test]
    fn malformed_tokenizer_blobs_reject_as_null() {        let cases: &[(&str, &str)] = &[
            ("invalid json", r#"{not json"#),
            ("top-level array", r#"[1,2,3]"#),
            ("empty object", r#"{}"#),
            ("model type wrong", r#"{"model":{"type":"Nope"}}"#),
            ("vocab array", r#"{"model":{"type":"BPE","vocab":[1,2,3],"merges":[]}}"#),
            ("vocab value string", r#"{"model":{"type":"BPE","vocab":{"a":"x"},"merges":[]}}"#),
            ("merges object", r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":{"x":1}}}"#),
            ("merges number", r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":5}}"#),
            ("merge triple", r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[["a","b","c"]]}}"#),
            ("merge single", r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a"]]}}"#),
            ("merge non-string", r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[5]}}"#),
            ("merge unknown token", r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a","zzz"]]}}"#),
            ("merge string overflow", r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a b"]}}"#),
            ("merge tuple overflow", r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[["a","b"]]}}"#),
        ];
        for (name, json) in cases {
            let handle = nt_tokenizer_create(json.as_ptr(), json.len());
            assert!(handle.is_null(), "{name} must reject to a null handle");
        }
    }

    /// A half-legal vocab (two keys sharing one id) is tolerated upstream; it
    /// must still load and encode without panicking or leaving a half-built
    /// handle behind.
    #[test]
    fn half_legal_tokenizer_encodes_without_panic() {
        let json = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":0},"merges":[]}}"#;
        let handle = nt_tokenizer_create(json.as_ptr(), json.len());
        assert!(!handle.is_null(), "dup-id vocab is tolerated by the upstream model");

        let mut out = NtEncodeResult::empty();
        assert_eq!(
            nt_tokenizer_encode(handle, b"ab".as_ptr() as *const c_char, 2, 0, &mut out),
            0
        );
        nt_encode_result_free(&mut out);
        nt_tokenizer_free(handle);
    }

    /// Direct tests of the layout pre-check itself, so a rejection is proven to
    /// happen before `Tokenizer::from_bytes` rather than only being a null
    /// handle returned after an upstream panic was caught.
    #[test]
    fn bpe_layout_precheck_rejects_or_allows_by_layout() {
        let check = |json: &str| bpe_merge_layout_safe(json.as_bytes());

        // Legal merge, both in vocab, concatenation fits the longest key.
        assert!(check(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]}}"#));
        // Out-of-vocabulary pair but concatenation stays within max_len: the
        // layout is safe, the OOV members are left to the upstream decoder.
        assert!(check(r#"{"model":{"type":"BPE","vocab":{"ab":0},"merges":[["a","b"]]}}"#));
        // Out-of-vocabulary right token that also overflows: the length guard
        // rejects it even though b is not in vocab.
        assert!(!check(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a","zzzz"]]}}"#));
        // Legacy string merge form, overflowing.
        assert!(!check(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":["a zzzz"]}}"#));
        // continuing_subword_prefix: right token shorter than the prefix underflows.
        assert!(!check(r#"{"model":{"type":"BPE","continuing_subword_prefix":"__","vocab":{"__a":0,"b":1},"merges":[["__a","b"]]}}"#));
        // Prefix present, right token carries it and is long enough.
        assert!(check(r#"{"model":{"type":"BPE","continuing_subword_prefix":"__","vocab":{"a":0,"__b":1,"a__b":2},"merges":[["a","__b"]]}}"#));
        // The prefix content is not checked: an ASCII right token that does
        // not carry the prefix still slices at a valid boundary, so it is
        // left to the upstream deserializer.
        assert!(check(r###"{"model":{"type":"BPE","continuing_subword_prefix":"##","vocab":{"word":0},"merges":[["a","word"]]}}"###));
        // prefix_len cutting through a multi-byte char (é is 2 bytes) is
        // rejected: index 1 is not a char boundary.
        assert!(!check(r#"{"model":{"type":"BPE","continuing_subword_prefix":"x","vocab":{"éabc":0},"merges":[["x","éabc"]]}}"#));
        // prefix_len lands on a boundary after the precomposed é: safe.
        assert!(check(r#"{"model":{"type":"BPE","continuing_subword_prefix":"é","vocab":{"éabc":0},"merges":[["x","éabc"]]}}"#));
        // Decomposed é (e + combining acute): index 2 falls inside the
        // combining mark, not a boundary, so the slice is rejected.
        assert!(!check(r#"{"model":{"type":"BPE","continuing_subword_prefix":"é","vocab":{"e\u0301abc":0},"merges":[["x","e\u0301abc"]]}}"#));
        // Non-ASCII tokens count by UTF-8 bytes, not chars: ã is 2 bytes each,
        // so the merge length 4 exceeds the 2-byte longest key.
        assert!(!check(r#"{"model":{"type":"BPE","vocab":{"ã":0},"merges":[["ã","ã"]]}}"#));
        // A safe OOV first pair must not short-circuit the scan: the second
        // OOV pair still overflows and the whole pre-check must reject.
        assert!(!check(r#"{"model":{"type":"BPE","vocab":{"ab":0},"merges":[["a","b"],["a","zzzz"]]}}"#));
        // An unparseable first pair likewise must not skip the overflowing
        // pair that follows it.
        assert!(!check(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[[1],["a","zzzz"]]}}"#));
    }
}
