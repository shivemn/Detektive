//! Reading the weights file: the safetensors layout (an 8-byte little-endian
//! header length, a JSON header naming each tensor's type, shape and byte
//! range, then the raw data). Only f32 tensors are accepted, which is all
//! `detektive_ml.gnn.export` writes.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub fn read(path: &Path) -> Result<HashMap<String, Tensor>> {
    let blob = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&blob).with_context(|| format!("reading {}", path.display()))
}

pub fn parse(blob: &[u8]) -> Result<HashMap<String, Tensor>> {
    ensure!(blob.len() >= 8, "too short for a safetensors file");
    let n = u64::from_le_bytes(blob[..8].try_into().expect("8 bytes")) as usize;
    ensure!(blob.len() >= 8 + n, "header runs past the end of the file");
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&blob[8..8 + n])?;
    let body = &blob[8 + n..];
    let mut out = HashMap::new();
    for (name, value) in header {
        if name == "__metadata__" {
            continue;
        }
        let e: Entry = serde_json::from_value(value).with_context(|| format!("tensor {name}"))?;
        if e.dtype != "F32" {
            bail!("tensor {name} is {}, only F32 is supported", e.dtype);
        }
        let [start, end] = e.data_offsets;
        let count: usize = e.shape.iter().product();
        ensure!(
            start <= end && end <= body.len() && end - start == count * 4,
            "tensor {name}: byte range {start}..{end} does not fit its shape {:?}",
            e.shape
        );
        let data = body[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        out.insert(
            name,
            Tensor {
                shape: e.shape,
                data,
            },
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[f32]) -> Vec<u8> {
        let mut h = header.as_bytes().to_vec();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        for x in data {
            out.extend(x.to_le_bytes());
        }
        out
    }

    #[test]
    fn reads_tensors() {
        let blob = file(
            r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[16,20]},"__metadata__":{"x":"y"}}"#,
            &[1.0, 2.0, 3.0, 4.0, -0.5],
        );
        let t = parse(&blob).unwrap();
        assert_eq!(t["a"].shape, vec![2, 2]);
        assert_eq!(t["a"].data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t["b"].data, vec![-0.5]);
    }

    #[test]
    fn refuses_bad_files() {
        let wrong_size = file(
            r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
            &[1.0, 2.0],
        );
        assert!(parse(&wrong_size).is_err());
        let half = file(
            r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#,
            &[1.0],
        );
        assert!(parse(&half).is_err());
        assert!(parse(&[1, 2, 3]).is_err());
    }
}
