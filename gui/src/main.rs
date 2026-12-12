#![windows_subsystem = "windows"]

use rfd::{FileDialog, MessageButtons, MessageDialog, MessageDialogResult};
use serde_json::Value;
use slint::winit_030::{EventResult, WinitWindowAccessor, winit::event::WindowEvent};
use slint::{CloseRequestResponse, ComponentHandle, Image, Rgba8Pixel, SharedPixelBuffer};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

slint::slint! { #[edition = "1.19"] export { InkPlane } from "main.slint"; }

#[cfg(test)]
mod tests;

fn encoder_options(ui: &InkPlane, cmd: &mut Command) {
    let (mode, preset) = match ui.get_mode() {
        1 => ("traditional", ["p1-gs", "p2"][ui.get_preset() as usize]),
        2 => ("neural", "n17"),
        3 => (
            "lossless",
            ["l1", "l2", "l3", "mmax"][ui.get_preset() as usize],
        ),
        _ => ("fusion", "p1"),
    };
    let device = if matches!(preset, "l2" | "l3") {
        "cpu"
    } else {
        ["auto", "d3d12-linalg", "vulkan", "d3d12", "d3d11", "cpu"][ui.get_device() as usize]
    };
    cmd.args(["-mode", mode, "-preset", preset, "-device", device]);
    if mode != "lossless" {
        cmd.arg("-crf").arg(ui.get_crf().to_string());
    }
    if mode != "lossless" || ui.get_components() {
        cmd.args([
            "-pix_fmt",
            ["yuv444", "yuv422", "yuv420", "yuv400"][ui.get_subsampling() as usize],
            "-depth",
            ["8", "10", "12", "14", "16"][ui.get_depth() as usize],
            "-colorspace",
            ["ipt", "yuv"][ui.get_color_space() as usize],
        ]);
    }
}

fn image_cli() -> Command {
    let exe = std::env::current_exe()
        .unwrap()
        .with_file_name("ipl-image.exe");
    let mut cmd = Command::new(exe);
    cmd.creation_flags(0x08000000);
    cmd
}

fn check_devices(ui: &InkPlane) {
    let weak = ui.as_weak();
    std::thread::spawn(move || {
        let probe = image_cli()
            .arg("-devices")
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| serde_json::from_slice::<Value>(&out.stdout).ok())
            .and_then(|value| value["linalg"].as_bool());
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_availability(
                match probe {
                    Some(true) => "LinAlg 可用",
                    Some(false) => "LinAlg 不可用，自动模式将回退",
                    None => "设备检测失败，请检查同目录的 ipl-image.exe",
                }
                .into(),
            );
        });
    });
}

fn codec(input: &Path) -> Command {
    let mut cmd = image_cli();
    cmd.arg("-i").arg(input);
    cmd
}

fn run_codec(mut cmd: Command) -> Result<String, String> {
    let started = std::time::Instant::now();
    let output = cmd
        .output()
        .map_err(|err| format!("无法启动同目录的 ipl-image.exe  ·  {err}"))?;
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        let reason = error
            .lines()
            .rev()
            .find(|s| !s.trim().is_empty())
            .unwrap_or("未返回错误详情");
        return Err(format!("处理失败  ·  {reason}"));
    }
    let data: Value = serde_json::from_slice(&output.stdout).map_err(|_| "无法读取编解码结果")?;
    let device = data["device"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(|s| format!("  ·  {s}"))
        .unwrap_or_default();
    Ok(format!(
        "{} × {}  ·  {:.1} KiB{}  ·  {:.2} 秒",
        data["width"],
        data["height"],
        data["bytes"].as_f64().unwrap_or_default() / 1024.0,
        device,
        started.elapsed().as_secs_f64()
    ))
}

type Pixels = SharedPixelBuffer<Rgba8Pixel>;

fn preview(file: &Path) -> Option<Pixels> {
    let img = image::open(file).ok()?;
    let img = if img.width() > 1680 || img.height() > 1080 {
        img.thumbnail(1680, 1080)
    } else {
        img
    }
    .into_rgba8();
    Some(Pixels::clone_from_slice(
        img.as_raw(),
        img.width(),
        img.height(),
    ))
}

enum Finished {
    Message(String),
    Decoded(String, Option<Pixels>),
}

fn status(ui: &InkPlane, text: &str, failed: bool) {
    ui.set_status(text.into());
    ui.set_failed(failed);
}

fn process(
    ui: &InkPlane,
    label: &str,
    task: impl FnOnce() -> Result<Finished, String> + Send + 'static,
) {
    ui.set_busy(true);
    status(ui, label, false);
    let weak = ui.as_weak();
    std::thread::spawn(move || {
        let result = task();
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_busy(false);
            match result {
                Err(error) => status(&ui, &error, true),
                Ok(Finished::Message(text)) => status(&ui, &text, false),
                Ok(Finished::Decoded(text, pixels)) => {
                    ui.set_ready(true);
                    if let Some(pixels) = pixels {
                        ui.set_preview(Image::from_rgba8(pixels));
                        status(&ui, &text, false);
                    } else {
                        status(&ui, "解码成功，图片暂时无法预览，仍可另存为完整 PNG", false);
                    }
                }
            }
        });
    });
}

fn choose_image(ui: &InkPlane, file: &Path) {
    ui.set_input_path(file.to_string_lossy().as_ref().into());
    ui.set_output_path(file.with_extension("ipl").to_string_lossy().as_ref().into());
    status(ui, "", false);
}

fn extension(file: &Path, ext: &str) -> bool {
    file.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn encode(ui: &InkPlane) {
    let input = PathBuf::from(ui.get_input_path().trim().trim_matches('"'));
    if !input.is_file() || extension(&input, "ipl") {
        status(ui, "请选择要编码的静态图片", true);
        return;
    }
    let mut output = PathBuf::from(ui.get_output_path().trim().trim_matches('"'));
    if output.as_os_str().is_empty() {
        output = input.with_extension("ipl");
    } else if output.extension().is_none() {
        output.set_extension("ipl");
    }
    if !extension(&output, "ipl") || output.is_dir() {
        status(ui, "输出文件名须以 .ipl 结尾", true);
        return;
    }
    ui.set_output_path(output.to_string_lossy().as_ref().into());
    let mut cmd = codec(&input);
    encoder_options(ui, &mut cmd);
    if output.exists() {
        let confirm = ui.window().with_winit_window(|parent| {
            MessageDialog::new()
                .set_parent(parent)
                .set_title("替换文件")
                .set_description(format!("{} 已存在，是否替换？", output.display()))
                .set_buttons(MessageButtons::YesNo)
                .show()
        });
        if confirm != Some(MessageDialogResult::Yes) {
            return;
        }
        cmd.arg("-y");
    }
    cmd.arg(output);
    process(ui, "正在编码…", move || {
        Ok(Finished::Message(format!(
            "编码完成  ·  {}",
            run_codec(cmd)?
        )))
    });
}

fn decode(ui: &InkPlane, input: &Path, temp: PathBuf) {
    if !input.is_file() || !extension(input, "ipl") {
        status(ui, "请打开 .ipl 文件", true);
        return;
    }
    ui.set_decoding(true);
    ui.set_ready(false);
    ui.set_preview(Image::default());
    ui.set_filename(
        input
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .as_ref()
            .into(),
    );
    let mut cmd = codec(input);
    cmd.arg("-y").arg(&temp);
    process(ui, "正在解码…", move || {
        let stats = run_codec(cmd)?;
        Ok(Finished::Decoded(
            format!("解码完成  ·  {stats}"),
            preview(&temp),
        ))
    });
}

fn save_dialog(ui: &InkPlane, path: &Path, ext: &str) -> Option<PathBuf> {
    ui.window()
        .with_winit_window(|parent| {
            let mut dialog = FileDialog::new()
                .set_parent(parent)
                .add_filter(ext.to_ascii_uppercase(), &[ext]);
            if let Some(dir) = path.parent().filter(|p| p.is_dir()) {
                dialog = dialog.set_directory(dir);
            }
            if let Some(name) = path.file_name() {
                dialog = dialog.set_file_name(name.to_string_lossy());
            }
            dialog.save_file()
        })
        .flatten()
}

fn file_event(ui: &InkPlane, event: &WindowEvent, png: &Path) {
    if !ui.get_busy() {
        match event {
            WindowEvent::HoveredFile(_) => ui.set_hovering(true),
            WindowEvent::HoveredFileCancelled => ui.set_hovering(false),
            WindowEvent::DroppedFile(file) => {
                ui.set_hovering(false);
                if ui.get_decoding() || extension(file, "ipl") {
                    decode(ui, file, png.to_owned());
                } else {
                    choose_image(ui, file);
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    slint::BackendSelector::new()
        .backend_name("winit".into())
        .renderer_name("software".into())
        .select()?;
    let ui = InkPlane::new()?;
    // Only the preview is resized. Save copies the full-resolution PNG from this private directory.
    let dir = tempfile::tempdir()?;
    let png = dir.path().join("image.png");

    let weak = ui.as_weak();
    ui.on_browse_input(move || {
        let ui = weak.unwrap();
        if let Some(file) = ui
            .window()
            .with_winit_window(|parent| {
                FileDialog::new()
                    .set_parent(parent)
                    .set_title("选择输入图片")
                    .add_filter(
                        "图片",
                        &[
                            "png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp", "avif", "jxl",
                        ],
                    )
                    .add_filter("全部文件", &["*"])
                    .pick_file()
            })
            .flatten()
        {
            choose_image(&ui, &file);
        }
    });

    let weak = ui.as_weak();
    ui.on_browse_output(move || {
        let ui = weak.unwrap();
        if let Some(file) = save_dialog(&ui, Path::new(ui.get_output_path().as_str()), "ipl") {
            ui.set_output_path(file.to_string_lossy().as_ref().into());
        }
    });

    let weak = ui.as_weak();
    ui.on_encode(move || encode(&weak.unwrap()));

    let weak = ui.as_weak();
    let temp = png.clone();
    ui.on_browse_ipl(move || {
        let ui = weak.unwrap();
        if let Some(file) = ui
            .window()
            .with_winit_window(|parent| {
                FileDialog::new()
                    .set_parent(parent)
                    .add_filter("InkPlane", &["ipl"])
                    .pick_file()
            })
            .flatten()
        {
            decode(&ui, &file, temp.clone());
        }
    });

    let weak = ui.as_weak();
    let temp = png.clone();
    ui.on_save_png(move || {
        let ui = weak.unwrap();
        let name = Path::new(ui.get_filename().as_str()).with_extension("png");
        if let Some(file) = save_dialog(&ui, &name, "png") {
            if !extension(&file, "png") {
                status(&ui, "输出文件名须以 .png 结尾", true);
                return;
            }
            let source = temp.clone();
            process(&ui, "正在保存…", move || {
                std::fs::copy(source, &file).map_err(|err| format!("保存失败  ·  {err}"))?;
                Ok(Finished::Message(format!("已保存  ·  {}", file.display())))
            });
        }
    });

    let weak = ui.as_weak();
    ui.window().on_winit_window_event(move |_, event| {
        let Some(ui) = weak.upgrade() else {
            return EventResult::Propagate;
        };
        file_event(&ui, event, &png);
        EventResult::Propagate
    });

    let weak = ui.as_weak();
    ui.window().on_close_requested(move || {
        if weak.unwrap().get_busy() {
            CloseRequestResponse::KeepWindowShown
        } else {
            CloseRequestResponse::HideWindow
        }
    });
    check_devices(&ui);
    ui.run()?;
    Ok(())
}
