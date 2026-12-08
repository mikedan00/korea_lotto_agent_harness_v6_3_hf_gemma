//! 데이터 적재: 공식 CSV(UTF-8/CP949), LottoSpecial HTML-XLS, 병합·유효성 검사.
//! Python `src/data_loader.py` 와 같은 열 탐지 규칙을 따른다.

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Draw {
    pub round: i64,
    pub date: String,
    pub numbers: [u8; 6],
    pub bonus: u8,
    #[serde(skip)]
    pub source: String,
}

fn clean_col(c: &str) -> String {
    c.trim().trim_start_matches('\u{feff}').replace(' ', "")
}

/// 문자열에서 콤마를 제거하고 첫 정수 구간을 추출한다 (`_extract_int`).
pub fn extract_int(v: &str) -> Option<i64> {
    let s: String = v.chars().filter(|c| *c != ',').collect();
    let start = s.find(|c: char| c.is_ascii_digit())?;
    let digits: String = s[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// UTF-8(BOM 포함) → 실패 시 CP949(EUC-KR 상위집합)로 디코딩.
pub fn decode_bytes(bytes: &[u8]) -> String {
    let b = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => encoding_rs::EUC_KR.decode(b).0.into_owned(),
    }
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

struct Table {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn col(&self, names: &[&str]) -> Option<usize> {
        self.header.iter().position(|h| names.contains(&h.as_str()))
    }
}

fn parse_table(
    t: &Table,
    source: &str,
    draw_names: &[&str],
    date_names: &[&str],
    num_patterns: &[&str],
    bonus_names: &[&str],
    xls: bool,
) -> Result<Vec<Draw>> {
    let draw_col = t.col(draw_names).unwrap_or(0);
    let date_col = t.col(date_names);
    let mut ncols = Vec::new();
    for i in 1..=6 {
        for p in num_patterns {
            let name = p.replace("{}", &i.to_string());
            if let Some(c) = t.col(&[name.as_str()]) {
                ncols.push(c);
                break;
            }
        }
    }
    if ncols.len() < 6 {
        ncols = (0..t.header.len())
            .filter(|&c| c != draw_col && Some(c) != date_col)
            .filter(|&c| {
                if xls {
                    t.header[c].chars().any(|ch| ch.is_ascii_digit())
                } else {
                    !t.header[c].contains('보')
                }
            })
            .take(6)
            .collect();
    }
    let bonus_col = t
        .col(bonus_names)
        .or_else(|| t.header.iter().position(|h| h.contains('보')))
        .unwrap_or(if xls { 9 } else { 8 });
    if ncols.len() < 6 {
        bail!(
            "{source}: 본번호 열 6개를 찾지 못했습니다 (header={:?})",
            t.header
        );
    }
    let mut draws = Vec::new();
    for row in &t.rows {
        let get = |c: usize| row.get(c).map(String::as_str).unwrap_or("");
        let parsed = (|| {
            let round = extract_int(get(draw_col))?;
            let mut nums = [0u8; 6];
            for (k, &c) in ncols.iter().enumerate() {
                nums[k] = u8::try_from(extract_int(get(c))?).ok()?;
            }
            nums.sort_unstable();
            let bonus = u8::try_from(extract_int(get(bonus_col))?).ok()?;
            let date = date_col
                .map(|c| get(c).trim().to_string())
                .unwrap_or_default();
            Some(Draw {
                round,
                date,
                numbers: nums,
                bonus,
                source: source.to_string(),
            })
        })();
        if let Some(d) = parsed {
            draws.push(d);
        }
    }
    validate_draws(draws)
}

pub fn parse_csv_text(text: &str, source: &str) -> Result<Vec<Draw>> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or_else(|| anyhow!("{source}: 빈 CSV"))?;
    let t = Table {
        header: split_csv_line(header)
            .iter()
            .map(|c| clean_col(c))
            .collect(),
        rows: lines.map(split_csv_line).collect(),
    };
    parse_table(
        &t,
        source,
        &["회차", "round", "Round", "draw"],
        &["추첨일", "당첨일자", "date", "Date"],
        &["당첨번호{}", "당번{}", "n{}", "N{}"],
        &["보너스", "보볼", "bonus", "Bonus"],
        false,
    )
}

pub fn load_csv(path: &Path) -> Result<Vec<Draw>> {
    let bytes =
        std::fs::read(path).with_context(|| format!("CSV 읽기 실패: {}", path.display()))?;
    parse_csv_text(&decode_bytes(&bytes), &path.display().to_string())
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .trim()
        .to_string()
}

/// `<tr>` / `<td|th>` 단위로 첫 번째 HTML 표를 읽는다. 태그 이름은 대소문자 무시.
fn html_rows(html: &str) -> Vec<Vec<String>> {
    let lower = html.to_ascii_lowercase();
    let mut rows = Vec::new();
    let mut pos = 0;
    while let Some(tr) = lower[pos..].find("<tr") {
        let start = pos + tr;
        let end = lower[start..]
            .find("</tr")
            .map(|e| start + e)
            .unwrap_or(lower.len());
        let seg_l = &lower[start..end];
        let seg = &html[start..end];
        let mut cells = Vec::new();
        let mut cpos = 0;
        loop {
            let td = seg_l[cpos..].find("<td");
            let th = seg_l[cpos..].find("<th");
            let open = match (td, th) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => break,
            } + cpos;
            let Some(gt) = seg_l[open..].find('>') else {
                break;
            };
            let body_start = open + gt + 1;
            let close = ["</td", "</th", "<td", "<th"]
                .iter()
                .filter_map(|t| seg_l[body_start..].find(t))
                .min()
                .map(|c| body_start + c)
                .unwrap_or(seg_l.len());
            cells.push(strip_tags(&seg[body_start..close]));
            cpos = close;
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
        pos = end + 1;
        if pos >= lower.len() {
            break;
        }
    }
    rows
}

pub fn parse_html_xls_text(html: &str, source: &str) -> Result<Vec<Draw>> {
    let rows = html_rows(html);
    let hidx = rows
        .iter()
        .position(|r| r.iter().any(|c| clean_col(c) == "회차"))
        .unwrap_or(0);
    let Some(header) = rows.get(hidx) else {
        return Ok(vec![]);
    };
    let t = Table {
        header: header.iter().map(|c| clean_col(c)).collect(),
        rows: rows[hidx + 1..].to_vec(),
    };
    parse_table(
        &t,
        source,
        &["회차", "round", "Round"],
        &["당첨일자", "추첨일", "date", "Date"],
        &["당번{}", "당첨번호{}", "n{}", "N{}"],
        &["보볼", "보너스", "bonus", "Bonus"],
        true,
    )
}

pub fn load_html_xls(path: &Path) -> Result<Vec<Draw>> {
    let bytes =
        std::fs::read(path).with_context(|| format!("XLS 읽기 실패: {}", path.display()))?;
    parse_html_xls_text(&decode_bytes(&bytes), &path.display().to_string())
}

/// 확장자로 판별해 읽는다 (.xls/.html → HTML 표, 나머지 → CSV).
pub fn load_any(path: &Path) -> Result<Vec<Draw>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "xls" || ext == "html" || ext == "htm" {
        load_html_xls(path)
    } else {
        load_csv(path)
    }
}

pub fn validate_draws(mut draws: Vec<Draw>) -> Result<Vec<Draw>> {
    draws.sort_by_key(|d| d.round);
    let mut out: Vec<Draw> = Vec::with_capacity(draws.len());
    for d in draws {
        if out.last().map(|l| l.round) == Some(d.round) {
            continue;
        }
        let mut s = d.numbers;
        s.sort_unstable();
        if s.windows(2).any(|w| w[0] == w[1]) {
            bail!("본번호 중복: {}회 {:?}", d.round, d.numbers);
        }
        if !d.numbers.iter().all(|n| (1..=45).contains(n)) {
            bail!("본번호 범위 오류: {}회 {:?}", d.round, d.numbers);
        }
        if !(1..=45).contains(&d.bonus) {
            bail!("보너스 범위 오류: {}회 {}", d.round, d.bonus);
        }
        if d.numbers.contains(&d.bonus) {
            bail!("보너스와 본번호 중복: {}회", d.round);
        }
        out.push(d);
    }
    Ok(out)
}

/// 뒤에 오는 목록이 같은 회차를 덮어쓴다 (Python `merge_draws`).
pub fn merge_draws(lists: Vec<Vec<Draw>>) -> Result<Vec<Draw>> {
    let mut by_round = BTreeMap::new();
    for l in lists {
        for d in l {
            by_round.insert(d.round, d);
        }
    }
    validate_draws(by_round.into_values().collect())
}

pub fn load_history(paths: &[&Path]) -> Result<Vec<Draw>> {
    let mut pieces = Vec::new();
    for p in paths {
        if p.exists() {
            pieces.push(load_any(p)?);
        }
    }
    if pieces.is_empty() {
        bail!("CSV/XLS 데이터 파일을 찾지 못했습니다: {:?}", paths);
    }
    let draws = merge_draws(pieces)?;
    if draws.is_empty() {
        bail!("유효한 회차가 없습니다");
    }
    Ok(draws)
}

/// 회차 연속성 진단: 빠진 회차 목록.
pub fn missing_rounds(draws: &[Draw]) -> Vec<i64> {
    let mut miss = Vec::new();
    for w in draws.windows(2) {
        miss.extend(w[0].round + 1..w[1].round);
    }
    miss
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_and_html_parse() {
        let csv = "회차,추첨일,당첨번호1,당첨번호2,당첨번호3,당첨번호4,당첨번호5,당첨번호6,보너스\n2,2002.12.14,9,13,21,25,32,42,2\n1,2002.12.07,10,23,29,33,37,40,16\n";
        let d = parse_csv_text(csv, "t").unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].round, 1);
        assert_eq!(d[0].numbers, [10, 23, 29, 33, 37, 40]);
        let html = "<table><tr><th>회차</th><th>당첨일자</th><th>당번1</th><th>당번2</th><th>당번3</th><th>당번4</th><th>당번5</th><th>당번6</th><th>보볼</th></tr>\
                    <tr><td>1,001</td><td>2022</td><td>6</td><td>1</td><td>3</td><td>4</td><td>5</td><td>2</td><td>9</td></tr></table>";
        let d = parse_html_xls_text(html, "x").unwrap();
        assert_eq!(d[0].round, 1001);
        assert_eq!(d[0].numbers, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn rejects_bonus_dup() {
        let csv = "회차,추첨일,n1,n2,n3,n4,n5,n6,bonus\n1,x,1,2,3,4,5,6,6\n";
        assert!(parse_csv_text(csv, "t").is_err());
    }
}
