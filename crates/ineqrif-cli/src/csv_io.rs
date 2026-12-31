//! Zero-dependency RFC-4180 CSV reader for real-world empirical microdata:
//! - Handles quoted fields with embedded commas and escaped quotes
//! - Parses empty cells, `NA`, `NaN`, `.`, `NULL` as `f64::NAN`
//! - Auto-encodes string categorical columns to stable integer IDs
//! - Provides complete-case row filtering across arbitrary column subsets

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

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.is_empty() {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else if ch != '\r' {
            cur.push(ch);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

#[inline]
fn is_missing_token(s: &str) -> bool {
    s.is_empty()
        || s == "."
        || s.eq_ignore_ascii_case("na")
        || s.eq_ignore_ascii_case("nan")
        || s.eq_ignore_ascii_case("null")
        || s.eq_ignore_ascii_case("none")
        || s == "N/A"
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
        let headers: Vec<String> = parse_csv_line(&header_line)
            .into_iter()
            .map(|s| s.trim_start_matches('\u{feff}').to_string())
            .collect();
        let ncols = headers.len();
        let mut col_map = HashMap::new();
        for (i, h) in headers.iter().enumerate() {
            col_map.insert(h.clone(), i);
        }

        let mut cols = vec![Vec::new(); ncols];
        let mut str_maps: Vec<HashMap<String, f64>> = (0..ncols).map(|_| HashMap::new()).collect();
        let mut nrows = 0usize;

        for (line_no, line_res) in lines.enumerate() {
            let line = line_res.map_err(|e| format!("read error at line {}: {e}", line_no + 2))?;
            if line.trim().is_empty() {
                continue;
            }
            let parts = parse_csv_line(&line);
            if parts.len() != ncols {
                return Err(format!(
                    "line {} has {} columns, expected {ncols}",
                    line_no + 2,
                    parts.len()
                ));
            }
            for (j, tok) in parts.iter().enumerate() {
                let v = if is_missing_token(tok) {
                    f64::NAN
                } else if let Ok(num) = tok.parse::<f64>() {
                    num
                } else {
                    // Auto-encode non-numeric string category to deterministic integer ID (1..=K).
                    let next_id = (str_maps[j].len() + 1) as f64;
                    *str_maps[j].entry(tok.clone()).or_insert(next_id)
                };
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

    /// Returns row indices where ALL specified columns are finite (not NaN / Inf).
    /// When `positive_cols` is non-empty, additionally requires those columns to be `> 0.0`.
    pub fn complete_rows(
        &self,
        required_cols: &[&str],
        positive_cols: &[&str],
    ) -> Result<Vec<usize>, String> {
        let req: Vec<&[f64]> = required_cols
            .iter()
            .map(|c| self.col(c))
            .collect::<Result<Vec<_>, _>>()?;
        let pos: Vec<&[f64]> = positive_cols
            .iter()
            .map(|c| self.col(c))
            .collect::<Result<Vec<_>, _>>()?;

        let mut keep = Vec::with_capacity(self.nrows);
        'outer: for i in 0..self.nrows {
            for col in &req {
                if !col[i].is_finite() {
                    continue 'outer;
                }
            }
            for col in &pos {
                if !(col[i].is_finite() && col[i] > 0.0) {
                    continue 'outer;
                }
            }
            keep.push(i);
        }
        if keep.is_empty() {
            return Err("no complete non-missing rows remain after filtering".into());
        }
        Ok(keep)
    }

    pub fn extract_f64(&self, name: &str, rows: &[usize]) -> Result<Vec<f64>, String> {
        let c = self.col(name)?;
        Ok(rows.iter().map(|&i| c[i]).collect())
    }

    pub fn extract_u64(&self, name: &str, rows: &[usize]) -> Result<Vec<u64>, String> {
        let c = self.col(name)?;
        Ok(rows
            .iter()
            .map(|&i| c[i].round().max(0.0) as u64)
            .collect())
    }
}
