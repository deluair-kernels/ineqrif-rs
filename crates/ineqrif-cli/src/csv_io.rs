//! Minimal zero-dependency CSV reader for numeric tabular microdata.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

pub struct CsvTable {
    #[allow(dead_code)]
    pub headers: Vec<String>,
    pub col_map: HashMap<String, usize>,
    pub cols: Vec<Vec<f64>>,
    pub nrows: usize,
}

impl CsvTable {
    pub fn from_path(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("failed to open {path}: {e}"))?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header_line = lines
            .next()
            .ok_or_else(|| format!("empty CSV file: {path}"))?
            .map_err(|e| format!("read header error: {e}"))?;
        let headers: Vec<String> = header_line
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect();
        let ncols = headers.len();
        let mut col_map = HashMap::new();
        for (i, h) in headers.iter().enumerate() {
            col_map.insert(h.clone(), i);
        }

        let mut cols = vec![Vec::new(); ncols];
        let mut nrows = 0usize;

        for (line_no, line_res) in lines.enumerate() {
            let line = line_res.map_err(|e| format!("read error at line {}: {e}", line_no + 2))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() != ncols {
                return Err(format!(
                    "line {} has {} columns, expected {ncols}",
                    line_no + 2,
                    parts.len()
                ));
            }
            for (j, tok) in parts.iter().enumerate() {
                let v: f64 = tok.trim().parse().map_err(|_| {
                    format!(
                        "non-numeric value '{}' at line {} col '{}'",
                        tok.trim(),
                        line_no + 2,
                        headers[j]
                    )
                })?;
                cols[j].push(v);
            }
            nrows += 1;
        }

        Ok(Self {
            headers,
            col_map,
            cols,
            nrows,
        })
    }

    pub fn col(&self, name: &str) -> Result<&[f64], String> {
        let &idx = self
            .col_map
            .get(name)
            .ok_or_else(|| format!("column '{name}' not found in CSV"))?;
        Ok(&self.cols[idx])
    }

    pub fn col_u64(&self, name: &str) -> Result<Vec<u64>, String> {
        let c = self.col(name)?;
        Ok(c.iter().map(|&v| v.round().max(0.0) as u64).collect())
    }
}
