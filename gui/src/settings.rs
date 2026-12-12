use super::{FileDialog, InkPlane, Value, WinitWindowAccessor, image_cli};
use slint::ComponentHandle;
use std::{fs, path::PathBuf};

fn preference() -> PathBuf {
    PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_else(|| std::env::temp_dir().into()))
        .join("InkPlane")
        .join("ffmpeg.txt")
}

fn probe(path: &str) -> Result<(String, String), String> {
    let mut cmd = image_cli();
    cmd.arg("-find-ffmpeg");
    if !path.is_empty() {
        cmd.arg(path);
    }
    let result = cmd
        .output()
        .map_err(|e| format!("无法启动 ipl-image.exe  ·  {e}"))?;
    if !result.status.success() {
        return Err(if path.is_empty() {
            "未找到可用的 FFmpeg 和 FFprobe，请手动选择 ffmpeg.exe".into()
        } else {
            "验证失败，请检查 ffmpeg.exe、同目录的 ffprobe.exe 和所需动态库".into()
        });
    }
    let data: Value =
        serde_json::from_slice(&result.stdout).map_err(|_| "无法读取 FFmpeg 检测结果")?;
    Ok((
        data["ffmpeg"].as_str().ok_or("未返回 FFmpeg 路径")?.into(),
        data["version"].as_str().unwrap_or_default().into(),
    ))
}

fn check(ui: &InkPlane, path: String, startup: bool) {
    if ui.get_checking() {
        return;
    }
    ui.set_checking(true);
    ui.set_ffmpeg_error(false);
    ui.set_ffmpeg_note("正在检测 FFmpeg 和 FFprobe…".into());
    let weak = ui.as_weak();
    std::thread::spawn(move || {
        let mut result = probe(&path);
        let mut note = if path.is_empty() {
            "已自动选择可用的 FFmpeg"
        } else if startup {
            "正在使用已保存的路径"
        } else {
            "验证通过，已保存路径"
        };
        if startup && !path.is_empty() && result.is_err() {
            result = probe("");
            note = "已保存的路径不可用，本次改用自动搜索结果";
        }
        if !startup && let Ok((exe, _)) = &result {
            let file = preference();
            let saved = if path.is_empty() {
                fs::remove_file(file).or_else(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        Ok(())
                    } else {
                        Err(e)
                    }
                })
            } else {
                fs::create_dir_all(file.parent().unwrap()).and_then(|_| fs::write(file, exe))
            };
            if saved.is_err() {
                note = "已连接，但无法保存设置，仅本次生效";
            }
        }
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_checking(false);
            match result {
                Ok((exe, version)) => {
                    ui.set_ffmpeg_input(exe.as_str().into());
                    ui.set_ffmpeg(exe.into());
                    ui.set_ffmpeg_version(version.into());
                    ui.set_ffmpeg_note(note.into());
                }
                Err(error) => {
                    ui.set_ffmpeg_note(error.into());
                    ui.set_ffmpeg_error(true);
                }
            }
        });
    });
}

pub fn init(ui: &InkPlane) {
    let weak = ui.as_weak();
    ui.on_browse_ffmpeg(move || {
        let ui = weak.unwrap();
        if let Some(file) = ui
            .window()
            .with_winit_window(|parent| {
                FileDialog::new()
                    .set_parent(parent)
                    .set_title("选择 ffmpeg.exe")
                    .add_filter("FFmpeg", &["exe"])
                    .pick_file()
            })
            .flatten()
        {
            ui.set_ffmpeg_input(file.to_string_lossy().as_ref().into());
        }
    });
    let weak = ui.as_weak();
    ui.on_find_ffmpeg(move || check(&weak.unwrap(), String::new(), false));
    let weak = ui.as_weak();
    ui.on_save_ffmpeg(move || {
        let ui = weak.unwrap();
        let path = ui.get_ffmpeg_input().trim().trim_matches('"').to_owned();
        if !path.is_empty() {
            check(&ui, path, false);
        }
    });
    let saved = fs::read_to_string(preference()).unwrap_or_default();
    ui.set_ffmpeg_input(saved.as_str().into());
    check(ui, saved, true);
}
