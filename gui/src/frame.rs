use super::Pixels;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;
use tempfile::{NamedTempFile, TempDir};

#[derive(serde::Deserialize)]
struct Layout {
    width: u32,
    height: u32,
    alpha: bool,
    png_depth: u8,
    thumbnail_width: u32,
    thumbnail_height: u32,
}

pub struct Frame {
    dir: TempDir,
    layout: Layout,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Frame {
    pub fn load(dir: TempDir, data: serde_json::Value) -> Result<(Self, Pixels)> {
        let layout: Layout = serde_json::from_value(data)?;
        let (w, h) = (layout.width, layout.height);
        let (tw, th) = (layout.thumbnail_width, layout.thumbnail_height);
        let preview = dir.path().join("preview.rgba");
        if !(1..=262144).contains(&w)
            || !(1..=262144).contains(&h)
            || !matches!(layout.png_depth, 8 | 16)
            || !(1..=1680).contains(&tw)
            || !(1..=1080).contains(&th)
            || dir.path().join("frame.raw").metadata()?.len() != u64::from(w) * u64::from(h) * 8
            || preview.metadata()?.len() != u64::from(tw * th * 4)
        {
            return Err("Invalid RGBA frame size".into());
        }
        let pixels = Pixels::clone_from_slice(&std::fs::read(preview)?, tw, th);
        Ok((Self { dir, layout }, pixels))
    }

    pub fn save(&self, dest: &Path) -> Result<()> {
        let l = &self.layout;
        let mut input = BufReader::new(File::open(self.dir.path().join("frame.raw"))?);
        let mut tmp = NamedTempFile::new_in(dest.parent().unwrap_or(Path::new(".")))?;
        let mut enc = png::Encoder::new(tmp.as_file_mut(), l.width, l.height);
        enc.set_color(if l.alpha {
            png::ColorType::Rgba
        } else {
            png::ColorType::Rgb
        });
        enc.set_depth(if l.png_depth == 8 {
            png::BitDepth::Eight
        } else {
            png::BitDepth::Sixteen
        });
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header()?;
        let mut stream = writer.stream_writer_with_size(65536)?;
        let mut row = vec![0; l.width as usize * 8];
        let mut out = Vec::with_capacity(row.len());
        for _ in 0..l.height {
            input.read_exact(&mut row)?;
            out.clear();
            // PNG stores 16-bit samples in network byte order.
            for pixel in row.chunks_exact(8) {
                for c in pixel[..if l.alpha { 8 } else { 6 }].chunks_exact(2) {
                    out.push(c[1]);
                    if l.png_depth == 16 {
                        out.push(c[0]);
                    }
                }
            }
            stream.write_all(&out)?;
        }
        stream.finish()?;
        writer.finish()?;
        tmp.persist(dest)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn export_full_frame() {
        for (depth, alpha) in [(8, false), (8, true), (16, true), (16, false)] {
            let dir = tempfile::tempdir().unwrap();
            let dest = dir.path().join("test.png");
            let pixels: Vec<u16> = (0..2 * 3 * 4)
                .map(|i| {
                    if i % 4 == 3 && !alpha {
                        65535
                    } else if i == 3 {
                        0
                    } else if depth == 8 {
                        i * 257
                    } else {
                        i * 1909
                    }
                })
                .collect();
            fs::write(
                dir.path().join("frame.raw"),
                pixels
                    .iter()
                    .flat_map(|p| p.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            fs::write(dir.path().join("preview.rgba"), [0; 4]).unwrap();
            let (frame, preview) = Frame::load(
                dir,
                serde_json::json!({
                    "width": 2, "height": 3, "png_depth": depth, "alpha": alpha,
                    "thumbnail_width": 1, "thumbnail_height": 1,
                }),
            )
            .unwrap();
            assert_eq!(preview.width(), 1);
            frame.save(&dest).unwrap();
            let img = image::open(&dest).unwrap();
            assert_eq!(img.color().has_alpha(), alpha);
            assert_eq!(
                img.color().bytes_per_pixel(),
                (depth / 8) * if alpha { 4 } else { 3 }
            );
            assert_eq!(img.into_rgba16().as_raw(), &pixels);
        }
    }
}
