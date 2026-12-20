use super::*;
use slint::platform::{
    Clipboard, Platform, PointerEventButton, WindowAdapter, WindowEvent,
    software_renderer::{MinimalSoftwareWindow, RepaintBufferType},
};
use std::{cell::RefCell, rc::Rc};

struct Headless(Rc<MinimalSoftwareWindow>, Rc<RefCell<String>>);

#[test]
fn keeps_codec_diagnostics() {
    let mut command = Command::new("cmd.exe");
    command
        .args(["/D", "/C"])
        .raw_arg("(echo header & echo detail) 1>&2 & exit /b 5");
    let message = run_codec(command).unwrap_err();
    assert!(
        message.contains("header") && message.contains("detail"),
        "{message}"
    );
}

impl Platform for Headless {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, slint::PlatformError> {
        Ok(self.0.clone())
    }

    fn set_clipboard_text(&self, text: &str, clipboard: Clipboard) {
        if clipboard == Clipboard::DefaultClipboard {
            self.1.replace(text.into());
        }
    }
}

#[test]
fn encoder_and_decoder_pages() {
    let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    let clipboard = Rc::new(RefCell::new(String::new()));
    slint::platform::set_platform(Box::new(Headless(window.clone(), clipboard.clone()))).unwrap();
    let ui = InkPlane::new().unwrap();
    ui.show().unwrap();
    window.set_size(slint::PhysicalSize::new(840, 548));
    std::fs::create_dir_all("../build").unwrap();
    let render = |name: &str| {
        let mut pixels = slint::SharedPixelBuffer::<slint::Rgb8Pixel>::new(840, 548);
        window.request_redraw();
        assert!(window.draw_if_needed(|renderer| {
            renderer.render(pixels.make_mut_slice(), 840);
        }));
        image::save_buffer(
            format!("../build/gui-{name}.png"),
            pixels.as_bytes(),
            840,
            548,
            image::ColorType::Rgb8,
        )
        .unwrap();
    };
    let click = |x, y| {
        let position = slint::LogicalPosition::new(x, y);
        let button = PointerEventButton::Left;
        window.dispatch_event(WindowEvent::PointerPressed { position, button });
        window.dispatch_event(WindowEvent::PointerReleased { position, button });
    };
    let options = || encoder_options(&ui).join(" ");

    ui.set_ffmpeg("ffmpeg.exe".into());
    render("encode");
    assert_eq!(
        options(),
        "-mode fusion -preset p1 -device auto -crf 36 -pix_fmt yuv420 -depth 10 -colorspace ipt"
    );
    ui.set_preset(1);
    assert!(options().contains("fusion -preset i2 "));
    ui.set_preset(0);
    let input = PathBuf::from(r"C:\图片 目录\教师.png");
    file_event(&ui, &super::WindowEvent::HoveredFile(input.clone()));
    assert!(ui.get_hovering());
    file_event(&ui, &super::WindowEvent::DroppedFile(input));
    assert!(!ui.get_hovering());
    assert_eq!(ui.get_output_path(), r"C:\图片 目录\教师.ipl");
    click(550., 174.);
    assert!(options().contains("traditional -preset p1-fast "));
    for (index, name) in [(4, "p1-ties"), (5, "p2-mix"), (6, "p2-pipe")] {
        ui.set_preset(index);
        assert!(options().contains(&format!("traditional -preset {name} ")));
    }
    for number in 2..=7 {
        ui.set_preset(number + 5);
        assert!(options().contains(&format!("traditional -preset preset{number} ")));
    }
    ui.set_preset(3);
    assert!(options().contains("traditional -preset p2-tc "));
    ui.set_preset(1);
    ui.set_device(1);
    ui.set_crf(1);
    assert!(options().contains("traditional -preset p2 -device d3d12-linalg -crf 1 "));
    click(650., 174.);
    assert!(options().contains("neural -preset n17 "));
    click(745., 174.);
    assert_eq!(options(), "-mode lossless -preset l1 -device d3d12-linalg");
    ui.set_preset(1);
    click(402., 297.);
    ui.set_subsampling(3);
    ui.set_depth(4);
    ui.set_color_space(1);
    render("lossless");
    assert_eq!(
        options(),
        "-mode lossless -preset l2 -device cpu -pix_fmt yuv400 -depth 16 -colorspace yuv"
    );
    click(670., 35.);
    assert_eq!(ui.get_page(), 1);
    render("decode");
    let img = image::open("../build/gui-encode.png").unwrap().into_rgba8();
    let pixels = Pixels::clone_from_slice(img.as_raw(), img.width(), img.height());
    assert_eq!(pixels.width(), 840);
    ui.set_preview(Image::from_rgba8(pixels));
    ui.set_ready(true);
    render("preview");
    let error_path = PathBuf::from("invalid.png");
    file_event(&ui, &super::WindowEvent::DroppedFile(error_path));
    assert!(ui.get_failed());
    let details =
        "处理失败  ·  读取图片失败\n[libjxl] Image parameters invalid\nget_buffer() failed";
    status(&ui, details, true);
    assert_eq!(ui.get_status(), "处理失败  ·  读取图片失败");
    click(600., 510.);
    assert!(ui.get_details_open());
    assert_eq!(ui.get_error_text(), details);
    render("error");
    click(751., 125.);
    assert_eq!(*clipboard.borrow(), details);
    click(600., 510.);
    assert!(!ui.get_details_open());
    let root = tempfile::tempdir().unwrap();
    let folder = root.path().join("测试 图片");
    std::fs::create_dir(&folder).unwrap();
    file_event(&ui, &super::WindowEvent::DroppedFile(folder.clone()));
    assert_eq!(ui.get_page(), 0);
    assert!(ui.get_error_text().is_empty());
    assert!(ui.get_folder());
    assert_eq!(
        ui.get_output_path(),
        batch::default_output(&folder).to_str().unwrap()
    );
    ui.set_input_path(r"D:\图片\原图".into());
    ui.set_output_path(r"D:\图片\原图_IPL".into());
    ui.set_mode(0);
    ui.set_preset(0);
    ui.set_device(0);
    ui.set_crf(36);
    ui.set_subsampling(2);
    ui.set_depth(1);
    render("folder");
    click(765., 35.);
    assert_eq!(ui.get_page(), 2);
    ui.set_ffmpeg("".into());
    ui.set_checking(true);
    ui.set_ffmpeg_note("正在检测 FFmpeg 和 FFprobe…".into());
    render("settings");
    ui.set_checking(false);
    file_event(&ui, &super::WindowEvent::DroppedFile(folder.clone()));
    assert_eq!(ui.get_ffmpeg_input(), folder.to_str().unwrap());
    assert!(ui.get_ffmpeg().is_empty());
}
