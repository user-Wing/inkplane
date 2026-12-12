use super::*;
use slint::platform::{
    Platform, PointerEventButton, WindowAdapter, WindowEvent,
    software_renderer::{MinimalSoftwareWindow, RepaintBufferType},
};
use std::rc::Rc;

struct Headless(Rc<MinimalSoftwareWindow>);
impl Platform for Headless {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, slint::PlatformError> {
        Ok(self.0.clone())
    }
}

#[test]
fn encoder_and_decoder_pages() {
    let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    slint::platform::set_platform(Box::new(Headless(window.clone()))).unwrap();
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
    let options = || {
        let mut cmd = Command::new("ipl-image.exe");
        encoder_options(&ui, &mut cmd);
        cmd.get_args()
            .map(|s| s.to_str().unwrap())
            .collect::<Vec<_>>()
            .join(" ")
    };

    render("encode");
    assert_eq!(
        options(),
        "-mode fusion -preset p1 -device auto -crf 36 -pix_fmt yuv420 -depth 10 -colorspace ipt"
    );
    let fake = Path::new("preview.png");
    let input = PathBuf::from(r"C:\图片 目录\教师.png");
    file_event(&ui, &super::WindowEvent::HoveredFile(input.clone()), fake);
    assert!(ui.get_hovering());
    file_event(&ui, &super::WindowEvent::DroppedFile(input), fake);
    assert!(!ui.get_hovering());
    assert_eq!(ui.get_output_path(), r"C:\图片 目录\教师.ipl");
    click(550., 174.);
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
    click(760., 35.);
    assert!(ui.get_decoding());
    render("decode");
    let pixels = preview(Path::new("../build/gui-encode.png")).unwrap();
    assert_eq!(pixels.width(), 840);
    ui.set_preview(Image::from_rgba8(pixels));
    ui.set_ready(true);
    render("preview");
    let error_path = PathBuf::from("invalid.png");
    file_event(&ui, &super::WindowEvent::DroppedFile(error_path), fake);
    assert!(ui.get_failed());
}
