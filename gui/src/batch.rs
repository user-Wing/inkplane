use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub const EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "jfif", "bmp", "tif", "tiff", "webp", "avif", "jxl", "heic", "heif",
    "gif", "apng", "jp2", "j2k", "tga", "ppm", "pgm", "pam", "qoi", "exr",
];

pub fn default_output(input: &Path) -> PathBuf {
    let mut name = input.file_name().unwrap_or_default().to_owned();
    name.push("_IPL");
    input.with_file_name(name)
}

pub fn collect(input: &Path, output: &Path) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    let mut skip = None;
    if output.exists() {
        if !output.is_dir() {
            return Err("输出位置须为文件夹".into());
        }
        let source = input
            .canonicalize()
            .map_err(|e| format!("无法打开输入文件夹  ·  {e}"))?;
        let dest = output
            .canonicalize()
            .map_err(|e| format!("无法打开输出文件夹  ·  {e}"))?;
        if dest == source {
            return Err("请为批量编码选择不同的输出文件夹".into());
        }
        skip = dest.strip_prefix(source).ok().map(Path::to_owned);
    }
    let mut pending = vec![PathBuf::new()];
    let mut jobs = Vec::new();
    while let Some(relative) = pending.pop() {
        let dir = input.join(&relative);
        let error = |e| format!("无法读取文件夹 {}  ·  {e}", dir.display());
        let mut groups = BTreeMap::<String, Vec<_>>::new();
        for entry in fs::read_dir(&dir).map_err(error)? {
            let entry = entry.map_err(error)?;
            let info = entry.metadata().map_err(error)?;
            let file = relative.join(entry.file_name());
            if info.is_dir() {
                // Directory reparse points include junctions, which can loop back to an ancestor.
                if info.file_attributes() & 0x400 == 0 && skip.as_ref() != Some(&file) {
                    pending.push(file);
                }
            } else if info.is_file()
                && file
                    .extension()
                    .is_some_and(|ext| EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
            {
                let stem = file.file_stem().unwrap().to_string_lossy().to_lowercase();
                groups.entry(stem).or_default().push(file);
            }
        }
        // Process shorter prefixes first so a.jpg.ipl cannot also be claimed by a.jpg.png.
        let mut expanded = HashSet::new();
        for (stem, files) in groups {
            let keep_extension = files.len() > 1 || expanded.contains(&stem);
            for file in files {
                let target = if keep_extension {
                    expanded.insert(file.file_name().unwrap().to_string_lossy().to_lowercase());
                    file.with_added_extension("ipl")
                } else {
                    file.with_extension("ipl")
                };
                jobs.push((input.join(file), output.join(target)));
            }
        }
    }
    jobs.sort_unstable();
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_output_and_duplicate_names() {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("原始 图");
        assert_eq!(default_output(&input), root.path().join("原始 图_IPL"));
        let output = input.join("结果");
        fs::create_dir_all(input.join("子/集")).unwrap();
        fs::create_dir_all(&output).unwrap();
        for file in [
            "A.JPG",
            "a.png",
            "a.png.jpg",
            "子/集/a.AVIF",
            "子/b.jxl",
            "c.txt",
            "d.ipl",
            "结果/e.jpg",
        ] {
            fs::write(input.join(file), []).unwrap();
        }
        fs::write(output.join("a.png.ipl"), []).unwrap();
        let jobs = collect(&input, &output).unwrap();
        assert_eq!(jobs.len(), 5);
        for (src, dst) in [
            ("A.JPG", "A.JPG.ipl"),
            ("a.png", "a.png.ipl"),
            ("a.png.jpg", "a.png.jpg.ipl"),
            ("子/集/a.AVIF", "子/集/a.ipl"),
            ("子/b.jxl", "子/b.ipl"),
        ] {
            assert!(jobs.contains(&(input.join(src), output.join(dst))));
        }
        assert!(collect(&input, &output.join("..")).is_err());
        assert!(collect(&input, &input.join("c.txt")).is_err());
    }
}
