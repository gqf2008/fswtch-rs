//! Just enough of the ONNX format (protobuf) to read an inference graph out of a model file:
//! its nodes (op, inputs, outputs, attributes), its tensors (initializers and Constant nodes),
//! the declared inputs/outputs with their shapes and the model's metadata strings.
//!
//! The protobuf reader is the one `fswtch-rs-vad`'s Silero weight reader uses, adapted from
//! `tinyasr/src/onnx.rs` (Apache-2.0), extended with nodes, attributes and the I/O / metadata
//! descriptions. The parser never trusts the file: lengths are bounds-checked, subgraph
//! recursion is bounded, and every error is a short static description — the caller turns it
//! into a contextual `anyhow::Error`.

use std::collections::BTreeMap;

/// A tensor's values. Types other than these never occur in the turn-taking models (strings,
/// doubles, fp16, …) and are read as an empty `U8` placeholder.
pub enum Data {
    F32(Vec<f32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Data,
}

/// One attribute of a node. Only the kinds the models use are kept.
pub enum AttrKind {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    String(String),
    Tensor(Tensor),
}

pub struct Attr {
    pub name: String,
    pub kind: AttrKind,
}

pub struct Node {
    pub op: String,
    pub name: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<Attr>,
}

/// A declared graph input or output: its name, ONNX element type (1 = float32) and shape
/// (`-1` for a dimension the file leaves open).
pub struct ValueInfo {
    pub name: String,
    pub elem_type: i64,
    pub dims: Vec<i64>,
}

pub struct Graph {
    pub nodes: Vec<Node>,
    /// Initializers plus `Constant` nodes, by output name.
    pub tensors: BTreeMap<String, Tensor>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub metadata: BTreeMap<String, String>,
}

impl Graph {
    pub fn parse(b: &[u8]) -> Result<Graph, &'static str> {
        let mut g = Graph {
            nodes: Vec::new(),
            tensors: BTreeMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            metadata: BTreeMap::new(),
        };
        let mut found = false;
        for f in Fields(b) {
            let (num, v) = f?;
            match num {
                7 => {
                    g.graph(v.bytes()?)?;
                    found = true;
                }
                // ModelProto.metadata_props: StringStringEntryProto (1 key, 2 value).
                14 => {
                    let (mut key, mut val) = (String::new(), String::new());
                    for e in Fields(v.bytes()?) {
                        let (en, ev) = e?;
                        match en {
                            1 => key = ev.string()?,
                            2 => val = ev.string()?,
                            _ => {}
                        }
                    }
                    g.metadata.insert(key, val);
                }
                _ => {}
            }
        }
        if !found {
            return Err("not an ONNX model");
        }
        Ok(g)
    }

    /// GraphProto: node 1, initializer 5, input 11, output 12.
    fn graph(&mut self, b: &[u8]) -> Result<(), &'static str> {
        for f in Fields(b) {
            let (num, v) = f?;
            match num {
                1 => self.node(v.bytes()?)?,
                5 => {
                    let (name, t) = tensor(v.bytes()?)?;
                    self.tensors.insert(name, t);
                }
                11 => self.inputs.push(value_info(v.bytes()?)),
                12 => self.outputs.push(value_info(v.bytes()?)),
                _ => {}
            }
        }
        Ok(())
    }

    /// NodeProto: input 1, output 2, name 3, op_type 4, attribute 5, domain 7.
    fn node(&mut self, b: &[u8]) -> Result<(), &'static str> {
        let mut n = Node {
            op: String::new(),
            name: String::new(),
            domain: String::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            attrs: Vec::new(),
        };
        for f in Fields(b) {
            let (num, v) = f?;
            match num {
                1 => n.inputs.push(v.string()?),
                2 => n.outputs.push(v.string()?),
                3 => n.name = v.string()?,
                4 => n.op = v.string()?,
                5 => n.attrs.push(attribute(v.bytes()?)?),
                7 => n.domain = v.string()?,
                _ => {}
            }
        }
        // A Constant node carries its tensor in its `value` attribute.
        if n.op == "Constant" {
            let value = n
                .attrs
                .iter_mut()
                .find(|a| a.name == "value")
                .map(|a| &mut a.kind);
            if let (Some(AttrKind::Tensor(t)), Some(out)) = (value, n.outputs.first()) {
                let data = std::mem::replace(&mut t.data, Data::U8(Vec::new()));
                let dims = t.dims.clone();
                self.tensors.insert(out.clone(), Tensor { dims, data });
            }
        }
        self.nodes.push(n);
        Ok(())
    }
}

/// AttributeProto: name 1, f 2, i 3, s 4, t 5, floats 7, ints 8.
fn attribute(b: &[u8]) -> Result<Attr, &'static str> {
    let (mut name, mut kind) = (String::new(), None);
    let mut ints = Vec::new();
    let mut saw_ints = false;
    for f in Fields(b) {
        let (num, v) = f?;
        match num {
            1 => name = v.string()?,
            2 => kind = Some(AttrKind::Float(v.float()?)),
            3 => kind = Some(AttrKind::Int(v.int()?)),
            4 => kind = Some(AttrKind::String(v.string()?)),
            5 => kind = Some(AttrKind::Tensor(tensor(v.bytes()?)?.1)),
            8 => {
                saw_ints = true;
                v.ints(&mut ints)?;
            }
            // float lists are not used by the graph
            _ => {}
        }
    }
    if kind.is_none() && saw_ints {
        kind = Some(AttrKind::Ints(ints));
    }
    Ok(Attr {
        name,
        kind: kind.unwrap_or(AttrKind::Int(0)),
    })
}

/// ValueInfoProto: name 1, type 2 (TypeProto: tensor_type 1 (Tensor: elem_type 1, shape 2
/// (TensorShapeProto: dim 1 (Dimension: dim_value 1, dim_param 2)))).
fn value_info(b: &[u8]) -> ValueInfo {
    let (mut name, mut elem_type, mut dims) = (String::new(), 0i64, Vec::new());
    for f in Fields(b) {
        let Ok((num, v)) = f else { break };
        match num {
            1 => name = v.string().unwrap_or_default(),
            2 => {
                for (tn, tv) in Fields(v.bytes().unwrap_or(&[])).flatten() {
                    if tn != 1 {
                        continue;
                    }
                    let Ok(tb) = tv.bytes() else { continue };
                    for (kn, kv) in Fields(tb).flatten() {
                        match kn {
                            1 => elem_type = kv.int().unwrap_or(0),
                            2 => {
                                for (sn, sv) in Fields(kv.bytes().unwrap_or(&[])).flatten() {
                                    if sn != 1 {
                                        continue;
                                    }
                                    let mut dim = -1i64;
                                    for (dn, dv) in Fields(sv.bytes().unwrap_or(&[])).flatten() {
                                        if dn == 1 {
                                            dim = dv.int().unwrap_or(-1);
                                        }
                                    }
                                    dims.push(dim);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ValueInfo {
        name,
        elem_type,
        dims,
    }
}

/// TensorProto: dims 1, data_type 2, float_data 4, int32_data 5, int64_data 7, name 8, raw_data 9.
fn tensor(b: &[u8]) -> Result<(String, Tensor), &'static str> {
    let (mut dims, mut ty, mut name) = (Vec::new(), 0, String::new());
    let (mut raw, mut floats, mut i32s, mut i64s): (&[u8], Vec<f32>, Vec<i64>, Vec<i64>) =
        (&[], Vec::new(), Vec::new(), Vec::new());
    for f in Fields(b) {
        let (num, v) = f?;
        match num {
            1 => {
                let mut d = Vec::new();
                v.ints(&mut d)?;
                for x in d {
                    dims.push(usize::try_from(x).map_err(|_| "ONNX model: negative tensor size")?);
                }
            }
            2 => ty = v.int()?,
            4 => v.floats(&mut floats)?,
            5 => v.ints(&mut i32s)?,
            7 => v.ints(&mut i64s)?,
            8 => name = v.string()?,
            9 => raw = v.bytes()?,
            _ => {}
        }
    }
    let n = dims
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or("ONNX model: tensor too large")?;
    if !raw.is_empty() {
        let elem = match ty {
            1 | 6 => 4,
            7 => 8,
            _ => 1,
        };
        if !raw.len().is_multiple_of(elem) {
            return Err("ONNX model: raw tensor data is not a whole number of elements");
        }
    }
    let data = match ty {
        1 if !raw.is_empty() => Data::F32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        ),
        1 => Data::F32(floats),
        2 if !raw.is_empty() => Data::U8(raw.to_vec()),
        2 => Data::U8(i32s.iter().map(|&x| x as u8).collect()),
        3 if !raw.is_empty() => Data::I8(raw.iter().map(|&x| x as i8).collect()),
        3 => Data::I8(i32s.iter().map(|&x| x as i8).collect()),
        6 if !raw.is_empty() => Data::I32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect(),
        ),
        6 => Data::I32(i32s.iter().map(|&x| x as i32).collect()),
        7 if !raw.is_empty() => Data::I64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
        ),
        7 => Data::I64(i64s),
        // other types (bool, strings, doubles) are never weights here
        _ => Data::U8(Vec::new()),
    };
    let len = match &data {
        Data::F32(v) => v.len(),
        Data::U8(v) => v.len(),
        Data::I8(v) => v.len(),
        Data::I32(v) => v.len(),
        Data::I64(v) => v.len(),
    };
    if len != n && !matches!(ty, 9 | 8 | 0 | 11) {
        return Err("ONNX model: tensor size does not match its shape");
    }
    Ok((name, Tensor { dims, data }))
}

// ---- protobuf wire format

enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
    Fixed64,
}

impl<'a> Value<'a> {
    fn bytes(&self) -> Result<&'a [u8], &'static str> {
        match self {
            Value::Bytes(b) => Ok(b),
            _ => Err("ONNX model: unexpected field type"),
        }
    }

    fn string(&self) -> Result<String, &'static str> {
        String::from_utf8(self.bytes()?.to_vec()).map_err(|_| "ONNX model: bad name")
    }

    fn int(&self) -> Result<i64, &'static str> {
        match self {
            Value::Varint(v) => Ok(*v as i64),
            _ => Err("ONNX model: unexpected field type"),
        }
    }

    fn float(&self) -> Result<f32, &'static str> {
        match self {
            Value::Fixed32(v) => Ok(f32::from_bits(*v)),
            _ => Err("ONNX model: unexpected field type"),
        }
    }

    /// A repeated float field, packed or one value.
    fn floats(&self, out: &mut Vec<f32>) -> Result<(), &'static str> {
        match self {
            Value::Fixed32(v) => out.push(f32::from_bits(*v)),
            Value::Bytes(b) => {
                out.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
            }
            _ => return Err("ONNX model: unexpected field type"),
        }
        Ok(())
    }

    /// A repeated integer field, packed or one value.
    fn ints(&self, out: &mut Vec<i64>) -> Result<(), &'static str> {
        match self {
            Value::Varint(v) => out.push(*v as i64),
            Value::Bytes(b) => {
                let mut p = 0;
                while p < b.len() {
                    out.push(varint(b, &mut p)? as i64);
                }
            }
            _ => return Err("ONNX model: unexpected field type"),
        }
        Ok(())
    }
}

fn varint(b: &[u8], p: &mut usize) -> Result<u64, &'static str> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let c = *b.get(*p).ok_or("ONNX model: truncated")?;
        *p += 1;
        v |= ((c & 0x7f) as u64) << shift;
        if c & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("ONNX model: bad varint")
}

/// The fields of one message: (field number, value).
struct Fields<'a>(&'a [u8]);

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>), &'static str>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let r = (|| {
            let b = self.0;
            let mut p = 0;
            let key = varint(b, &mut p)?;
            let v = match key & 7 {
                0 => Value::Varint(varint(b, &mut p)?),
                1 => {
                    p = p
                        .checked_add(8)
                        .filter(|&e| e <= b.len())
                        .ok_or("ONNX model: truncated")?;
                    Value::Fixed64
                }
                2 => {
                    let n =
                        usize::try_from(varint(b, &mut p)?).map_err(|_| "ONNX model: truncated")?;
                    let end = p
                        .checked_add(n)
                        .filter(|&e| e <= b.len())
                        .ok_or("ONNX model: truncated")?;
                    let s = &b[p..end];
                    p = end;
                    Value::Bytes(s)
                }
                5 => {
                    let c = b.get(p..p + 4).ok_or("ONNX model: truncated")?;
                    p += 4;
                    Value::Fixed32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                }
                _ => return Err("ONNX model: unsupported field type"),
            };
            if p > b.len() {
                return Err("ONNX model: truncated");
            }
            self.0 = &b[p..];
            Ok((key >> 3, v))
        })();
        if r.is_err() {
            self.0 = &[];
        }
        Some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_garbage_input_is_rejected() {
        assert!(Graph::parse(&[]).is_err());
        assert!(Graph::parse(b"not a protobuf").is_err());
        // A valid protobuf that is not an ONNX ModelProto (no field 7).
        assert_eq!(Graph::parse(&[0x08, 0x01]).err(), Some("not an ONNX model"));
    }

    #[test]
    fn an_empty_int_list_attribute_stays_an_empty_list() {
        // AttributeProto field 8 (repeated int64) present with length 0.
        let attr = attribute(&[0x42, 0x00]).unwrap();
        assert!(matches!(attr.kind, AttrKind::Ints(v) if v.is_empty()));
    }

    #[test]
    fn raw_tensor_data_must_hold_whole_elements() {
        // TensorProto: dims [1], data_type FLOAT, raw_data 5 bytes.
        let bytes = [0x08, 0x01, 0x10, 0x01, 0x4a, 0x05, 1, 2, 3, 4, 5];
        assert!(tensor(&bytes).is_err());
    }
}
