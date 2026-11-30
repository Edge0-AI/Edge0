mod download;
mod platform;
mod service;
mod storage;
use service::{Manager, Settings};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
use tauri::{Emitter, Manager as _};
#[tauri::command]
fn list_conversations(
    store: tauri::State<'_, storage::Store>,
) -> Result<Vec<storage::Archive>, String> {
    store.list()
}
#[tauri::command]
fn save_conversation(
    store: tauri::State<'_, storage::Store>,
    id: String,
    conversation: serde_json::Value,
) -> Result<(), String> {
    store.save(&id, &conversation)
}
#[tauri::command]
fn delete_conversation(store: tauri::State<'_, storage::Store>, id: String) -> Result<(), String> {
    store.delete(&id)
}
#[tauri::command]
fn load_totals(
    store: tauri::State<'_, storage::Store>,
) -> Result<Option<serde_json::Value>, String> {
    store.load_totals()
}
#[tauri::command]
fn save_totals(
    store: tauri::State<'_, storage::Store>,
    totals: serde_json::Value,
) -> Result<(), String> {
    store.save_totals(&totals)
}
#[tauri::command]
fn read_api_token(store: tauri::State<'_, storage::Store>) -> Result<Option<String>, String> {
    storage::read_token(&store.config)
}
#[tauri::command]
fn write_api_token(store: tauri::State<'_, storage::Store>, token: String) -> Result<(), String> {
    storage::write_token(&store.config, &token)
}
#[tauri::command]
async fn engine_info(executable: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let output = std::process::Command::new(executable)
            .arg("info")
            .output()
            .map_err(|_| "Cannot run the configured executable")?;
        if !output.status.success() {
            return Err(format!(
                "Executable check failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn choose_path(_app: tauri::AppHandle, directory: bool) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        #[cfg(target_os = "macos")]
        {
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            _app.run_on_main_thread(move || { let result = platform::choose_path(directory); let _ = sender.send(result); }).map_err(|_| "Cannot open the system file chooser")?;
            receiver.recv().map_err(|_| "The system file chooser closed unexpectedly")?
        }
        #[cfg(target_os = "windows")]
        {
        let output = std::process::Command::new("powershell.exe").args(["-NoProfile", "-STA", "-Command", if directory { "Add-Type -AssemblyName System.Windows.Forms; $picker = New-Object System.Windows.Forms.FolderBrowserDialog; if ($picker.ShowDialog() -eq 'OK') { $picker.SelectedPath }" } else { "Add-Type -AssemblyName System.Windows.Forms; $picker = New-Object System.Windows.Forms.OpenFileDialog; if ($picker.ShowDialog() -eq 'OK') { $picker.FileName }" }]).output();
        let output = output.map_err(|_| "Cannot open the system file chooser")?;
        if !output.status.success() {
            if String::from_utf8_lossy(&output.stderr).contains("-128") { return Ok(None); }
            return Err("The system file chooser failed".into());
        }
        let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        Ok((!selected.is_empty()).then_some(selected))
        }
    }).await.map_err(|e| e.to_string())?
}
// The download commands can wait on the network or on removing a large folder. Run them off the main thread
// (where a synchronous command runs on macOS) so the window stays responsive and can show "Measuring".
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())
}
#[tauri::command]
async fn measure_download(
    hub: tauri::State<'_, Arc<download::DownloadHub>>,
    id: String,
) -> Result<download::MeasureReport, String> {
    let hub = hub.inner().clone();
    blocking(move || hub.measure(&id)).await?
}
#[tauri::command]
async fn start_download(
    hub: tauri::State<'_, Arc<download::DownloadHub>>,
    id: String,
    source: String,
    directory: String,
) -> Result<(), String> {
    let hub = hub.inner().clone();
    blocking(move || hub.start(&id, &source, &directory)).await?
}
#[tauri::command]
async fn pause_download(
    hub: tauri::State<'_, Arc<download::DownloadHub>>,
    id: String,
) -> Result<(), String> {
    let hub = hub.inner().clone();
    blocking(move || hub.pause(&id)).await?
}
#[tauri::command]
async fn delete_download(
    hub: tauri::State<'_, Arc<download::DownloadHub>>,
    id: String,
) -> Result<(), String> {
    let hub = hub.inner().clone();
    blocking(move || hub.delete(&id)).await?
}
#[tauri::command]
fn download_snapshot(
    hub: tauri::State<'_, Arc<download::DownloadHub>>,
) -> Result<download::Snapshot, String> {
    hub.snapshot()
}
#[tauri::command]
async fn disk_free(path: String) -> Result<download::DiskReport, String> {
    blocking(move || download::DownloadHub::disk(&path)).await
}
#[tauri::command]
fn lan_address() -> Option<String> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:80").ok()?;
    match socket.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => {
            Some(ip.to_string())
        }
        _ => None,
    }
}
#[tauri::command]
async fn load_settings(state: tauri::State<'_, Arc<Manager>>) -> Result<Settings, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.settings())
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn attach_service(
    state: tauri::State<'_, Arc<Manager>>,
) -> Result<Option<service::AttachedService>, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.attach())
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
fn save_settings(state: tauri::State<'_, Arc<Manager>>, settings: Settings) -> Result<(), String> {
    state.save_settings(&settings)
}
#[tauri::command]
async fn inspect_assets(
    state: tauri::State<'_, Arc<Manager>>,
    settings: Settings,
) -> Result<Vec<service::Inspection>, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.inspect(&settings))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn start_service(
    state: tauri::State<'_, Arc<Manager>>,
    settings: Settings,
    model: String,
) -> Result<service::Service, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.start(&settings, &model))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn stop_service(state: tauri::State<'_, Arc<Manager>>) -> Result<(), String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.stop())
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn service_status(state: tauri::State<'_, Arc<Manager>>) -> Result<service::Status, String> {
    let manager = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || manager.status())
        .await
        .map_err(|e| e.to_string())
}
/// The directories the app keeps its state in: (data, config).  Data holds the conversation archive; config holds
/// the settings, the API token and serve-pid.json.  When `home` (EDGE0_HOME) is set and not blank, both are that
/// directory, for a process that cannot write the platform's own directories (a locked-down profile, a sandboxed
/// launcher, a portable copy); otherwise they are the platform directories, as before.
fn state_directories<E>(
    home: Option<std::ffi::OsString>,
    data: impl FnOnce() -> Result<std::path::PathBuf, E>,
    config: impl FnOnce() -> Result<std::path::PathBuf, E>,
) -> Result<(std::path::PathBuf, std::path::PathBuf), E> {
    match home {
        Some(path) if !path.to_string_lossy().trim().is_empty() => {
            let directory = std::path::PathBuf::from(path);
            Ok((directory.clone(), directory))
        }
        _ => Ok((data()?, config()?)),
    }
}
fn show_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}
fn tray_dot_color(state: service::TrayState) -> [u8; 4] {
    match state {
        service::TrayState::Running => [34, 197, 94, 255],   // green
        service::TrayState::Starting => [245, 158, 11, 255], // yellow/amber
        service::TrayState::Stopped => [239, 68, 68, 255],   // red
    }
}
fn tray_status_label(state: service::TrayState, model: Option<&str>) -> String {
    match (state, model) {
        (service::TrayState::Running, Some(m)) => format!("Service: Running ({m})"),
        (service::TrayState::Running, None) => "Service: Running".into(),
        (service::TrayState::Starting, Some(m)) => format!("Service: Starting ({m})…"),
        (service::TrayState::Starting, None) => "Service: Starting…".into(),
        (service::TrayState::Stopped, _) => "Service: Stopped".into(),
    }
}
fn menu_status_dot_icon(state: service::TrayState) -> tauri::image::Image<'static> {
    let size: u32 = 16;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let center = size as f32 * 0.5;
    let r = 3.8f32;
    let dot = tray_dot_color(state);
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 + 0.5) - center;
            let dy = (y as f32 + 0.5) - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let idx = ((y * size + x) * 4) as usize;
                blend_pixel(&mut rgba[idx..idx + 4], dot, cov);
            }
        }
    }
    tauri::image::Image::new_owned(rgba, size, size)
}
fn tray_tooltip(state: service::TrayState, model: Option<&str>) -> String {
    match (state, model) {
        (service::TrayState::Running, Some(m)) => format!("Edge0 Chat — Running ({m})"),
        (service::TrayState::Running, None) => "Edge0 Chat — Service Running".into(),
        (service::TrayState::Starting, Some(m)) => format!("Edge0 Chat — Starting ({m})…"),
        (service::TrayState::Starting, None) => "Edge0 Chat — Service Starting…".into(),
        (service::TrayState::Stopped, _) => "Edge0 Chat — Service Stopped".into(),
    }
}
fn build_tray_menu(
    app: &tauri::AppHandle,
    state: service::TrayState,
    model: Option<&str>,
    models: &[String],
) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    let status_item = tauri::menu::IconMenuItem::with_id(
        app,
        "status",
        tray_status_label(state, model),
        false,
        Some(menu_status_dot_icon(state)),
        None::<&str>,
    )?;
    let sep = tauri::menu::PredefinedMenuItem::separator(app)?;
    let show_item =
        tauri::menu::MenuItem::with_id(app, "show", "Open Edge0 Chat", true, None::<&str>)?;
    let quit_item =
        tauri::menu::MenuItem::with_id(app, "quit", "Quit Edge0 Chat", true, None::<&str>)?;
    match state {
        service::TrayState::Running => {
            let stop_item =
                tauri::menu::MenuItem::with_id(app, "stop", "Stop Service", true, None::<&str>)?;
            tauri::menu::Menu::with_items(
                app,
                &[&status_item, &sep, &show_item, &stop_item, &quit_item],
            )
        }
        service::TrayState::Starting => {
            let starting_item = tauri::menu::MenuItem::with_id(
                app,
                "starting",
                "Starting…",
                false,
                None::<&str>,
            )?;
            tauri::menu::Menu::with_items(
                app,
                &[&status_item, &sep, &show_item, &starting_item, &quit_item],
            )
        }
        service::TrayState::Stopped => {
            if models.is_empty() {
                let start_item = tauri::menu::MenuItem::with_id(
                    app,
                    "start-pick",
                    "Start Service (Choose Model…)",
                    true,
                    None::<&str>,
                )?;
                tauri::menu::Menu::with_items(
                    app,
                    &[&status_item, &sep, &show_item, &start_item, &quit_item],
                )
            } else {
                let mut sub_items: Vec<tauri::menu::MenuItem<tauri::Wry>> =
                    Vec::with_capacity(models.len());
                for (i, path) in models.iter().enumerate() {
                    let base = std::path::Path::new(path)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| path.clone());
                    let label = if i == 0 {
                        format!("{base} (Default)")
                    } else {
                        base
                    };
                    sub_items.push(tauri::menu::MenuItem::with_id(
                        app,
                        format!("start-model:{i}"),
                        label,
                        true,
                        None::<&str>,
                    )?);
                }
                let refs: Vec<&dyn tauri::menu::IsMenuItem<tauri::Wry>> = sub_items
                    .iter()
                    .map(|item| item as &dyn tauri::menu::IsMenuItem<tauri::Wry>)
                    .collect();
                let start_sub = tauri::menu::Submenu::with_id_and_items(
                    app,
                    "start-sub",
                    "Start Service",
                    true,
                    &refs,
                )?;
                tauri::menu::Menu::with_items(
                    app,
                    &[&status_item, &sep, &show_item, &start_sub, &quit_item],
                )
            }
        }
    }
}
fn blend_pixel(dst: &mut [u8], src: [u8; 4], coverage: f32) {
    let sa = (src[3] as f32 / 255.0) * coverage.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 0.0 {
        return;
    }
    for c in 0..3 {
        let out_c = (src[c] as f32 * sa + dst[c] as f32 * da * (1.0 - sa)) / out_a;
        dst[c] = out_c.round().clamp(0.0, 255.0) as u8;
    }
    dst[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}
fn tray_icon_with_badge(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    state: service::TrayState,
) -> tauri::image::Image<'static> {
    let mut rgba = base_rgba.to_vec();
    let w = width as f32;
    let h = height as f32;
    let min_dim = w.min(h);
    let r_inner = (min_dim * 0.145).max(2.2);
    let ring = (min_dim * 0.035).max(0.9);
    let r_outer = r_inner + ring;
    let cx = w - r_outer - (min_dim * 0.01);
    let cy = h - r_outer - (min_dim * 0.01);
    let dot = tray_dot_color(state);
    let border = [18, 18, 22, 235];
    let x0 = (cx - r_outer - 1.5).floor().max(0.0) as u32;
    let x1 = (cx + r_outer + 1.5).ceil().min(w - 1.0) as u32;
    let y0 = (cy - r_outer - 1.5).floor().max(0.0) as u32;
    let y1 = (cy + r_outer + 1.5).ceil().min(h - 1.0) as u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = ((y * width + x) * 4) as usize;
            if dist <= r_outer + 0.75 {
                let outer_cov = (r_outer + 0.5 - dist).clamp(0.0, 1.0);
                let inner_cov = (r_inner + 0.5 - dist).clamp(0.0, 1.0);
                if outer_cov > 0.0 {
                    blend_pixel(&mut rgba[idx..idx + 4], border, outer_cov);
                }
                if inner_cov > 0.0 {
                    blend_pixel(&mut rgba[idx..idx + 4], dot, inner_cov);
                }
            }
        }
    }
    tauri::image::Image::new_owned(rgba, width, height)
}
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_http::init())
        .setup(|app| {
            let (home, config) = state_directories(
                std::env::var_os("EDGE0_HOME"),
                || app.path().app_data_dir(),
                || app.path().app_config_dir(),
            )?;
            std::fs::create_dir_all(&home)?;
            std::fs::create_dir_all(&config)?;
            let manager = Arc::new(Manager::new(config.clone())?);
            let downloads = Arc::new(download::DownloadHub::new(manager.clone()));
            // EDGE0_AUTOLOAD=1 loads the first configured asset directory shortly after start-up, without the UI,
            // so a load can be run unattended; with EDGE0_DEBUG_LOG set, each step of it is written to that file.
            if std::env::var("EDGE0_AUTOLOAD").as_deref() == Ok("1") {
                let auto = manager.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    match auto.settings() {
                        Ok(settings) => match settings.assets.first().cloned() {
                            Some(model) => match auto.start(&settings, &model) {
                                Ok(_) => service::trace_line("autoload: started"),
                                Err(e) => service::trace_line(&format!("autoload failed: {e}")),
                            },
                            None => service::trace_line("autoload: no asset configured"),
                        },
                        Err(e) => service::trace_line(&format!("autoload: settings failed: {e}")),
                    }
                });
            }
            app.manage(manager.clone());
            app.manage(downloads);
            app.manage(storage::Store::new(config, home));
            // Menu bar / system tray icon so the user can reopen the window or start/stop the background service.
            let initial_state = manager.tray_state();
            let initial_model = manager.active_model_name();
            let initial_models = manager.configured_models();
            let menu = build_tray_menu(
                app.handle(),
                initial_state,
                initial_model.as_deref(),
                &initial_models,
            )?;
            let base_icon = app.default_window_icon().map(|icon| {
                (
                    icon.rgba().to_vec(),
                    icon.width(),
                    icon.height(),
                )
            });
            let mut tray = tauri::tray::TrayIconBuilder::with_id("main-tray")
                .menu(&menu)
                .tooltip(tray_tooltip(initial_state, initial_model.as_deref()))
                .icon_as_template(false)
                .show_menu_on_left_click(false)
                .on_menu_event(move |app, event| {
                    let id = event.id.as_ref();
                    if id == "show" || id == "start-pick" {
                        show_main_window(app);
                    } else if id == "stop" {
                        let _ = app.emit("tray-service-stopped", ());
                        let mgr = app.state::<Arc<Manager>>().inner().clone();
                        std::thread::spawn(move || {
                            let _ = mgr.stop();
                        });
                    } else if let Some(idx_str) = id.strip_prefix("start-model:") {
                        if let Ok(idx) = idx_str.parse::<usize>() {
                            let mgr = app.state::<Arc<Manager>>().inner().clone();
                            let models = mgr.configured_models();
                            if let Some(model) = models.get(idx).cloned() {
                                let app_handle = app.clone();
                                let _ = app_handle.emit("tray-service-starting", &model);
                                std::thread::spawn(move || match mgr.settings() {
                                    Ok(settings) => match mgr.start(&settings, &model) {
                                        Ok(svc) => {
                                            let _ = app_handle.emit(
                                                "tray-service-started",
                                                service::AttachedService {
                                                    url: svc.url,
                                                    pid: svc.pid,
                                                    model,
                                                },
                                            );
                                        }
                                        Err(e) => {
                                            let _ = app_handle.emit("tray-service-failed", e);
                                        }
                                    },
                                    Err(e) => {
                                        let _ = app_handle.emit("tray-service-failed", e);
                                    }
                                });
                            }
                        }
                    } else if id == "quit" {
                        app.exit(0);
                    }
                })
                .on_tray_icon_event(|tray, event| {
                    if let tauri::tray::TrayIconEvent::Click {
                        button: tauri::tray::MouseButton::Left,
                        button_state: tauri::tray::MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });
            if let Some((ref rgba, w, h)) = base_icon {
                tray = tray.icon(tray_icon_with_badge(rgba, w, h, initial_state));
            }
            let tray_handle = tray.build(app)?;
            // Poll service tray state so the menu bar status dot (green/yellow/red) and menu stay live.
            let poll_mgr = manager.clone();
            let poll_app = app.handle().clone();
            std::thread::spawn(move || {
                let mut last = (initial_state, initial_model, initial_models);
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let now_state = poll_mgr.tray_state();
                    let now_model = poll_mgr.active_model_name();
                    let now_models = poll_mgr.configured_models();
                    if (now_state, now_model.as_deref(), now_models.as_slice())
                        != (last.0, last.1.as_deref(), last.2.as_slice())
                    {
                        let _ = tray_handle
                            .set_tooltip(Some(tray_tooltip(now_state, now_model.as_deref())));
                        if let Ok(new_menu) = build_tray_menu(
                            &poll_app,
                            now_state,
                            now_model.as_deref(),
                            &now_models,
                        ) {
                            let _ = tray_handle.set_menu(Some(new_menu));
                        }
                        if now_state != last.0 {
                            if let Some((ref rgba, w, h)) = base_icon {
                                let _ = tray_handle
                                    .set_icon(Some(tray_icon_with_badge(rgba, w, h, now_state)));
                                let _ = tray_handle.set_icon_as_template(false);
                            }
                        }
                        last = (now_state, now_model, now_models);
                    }
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let manager = window.state::<Arc<Manager>>();
                if manager.keep_running_in_background() {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            lan_address,
            load_settings,
            attach_service,
            save_settings,
            inspect_assets,
            start_service,
            stop_service,
            service_status,
            list_conversations,
            save_conversation,
            delete_conversation,
            load_totals,
            save_totals,
            read_api_token,
            write_api_token,
            engine_info,
            choose_path,
            measure_download,
            start_download,
            pause_download,
            delete_download,
            download_snapshot,
            disk_free
        ])
        .build(tauri::generate_context!())
        .expect("Failed to initialize Edge0 Chat");
    let shutdown = Arc::new(AtomicU8::new(0));
    app.run(move |handle, event| {
        #[cfg(target_os = "macos")]
        if let tauri::RunEvent::Reopen { .. } = event {
            show_main_window(handle);
            return;
        }
        // Native application termination can deliver Exit without ExitRequested.
        // The event loop is already closing, so this fallback must join cleanup
        // synchronously instead of dispatching another event-loop exit request.
        if matches!(event, tauri::RunEvent::Exit) {
            if let Some(downloads) = handle.try_state::<Arc<download::DownloadHub>>() {
                downloads.pause_all();
            }
            let manager = handle.state::<Arc<Manager>>();
            if manager.keep_running_in_background() {
                manager.detach();
            } else {
                let _ = manager.shutdown();
            }
            shutdown.store(2, Ordering::SeqCst);
            return;
        }
        if let tauri::RunEvent::ExitRequested { api, .. } = event {
            match shutdown.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst) {
                Err(2) => return,
                Err(_) => {
                    api.prevent_exit();
                    return;
                }
                Ok(_) => {}
            }
            api.prevent_exit();
            let shutdown = shutdown.clone();
            let manager = handle.state::<Arc<Manager>>().inner().clone();
            let downloads = handle.state::<Arc<download::DownloadHub>>().inner().clone();
            let keep_bg = manager.keep_running_in_background();
            manager.begin_shutdown();
            let handle = handle.clone();
            std::thread::spawn(move || {
                downloads.pause_all();
                if keep_bg {
                    manager.detach();
                } else {
                    let _ = manager.stop();
                }
                shutdown.store(2, Ordering::SeqCst);
                handle.exit(0);
            });
        }
    });
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    #[test]
    fn edge0_home_holds_settings_archive_and_pid_record() {
        let home = std::env::temp_dir().join(format!("edge0-home-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let platform = |name: &str| -> Result<PathBuf, String> {
            Err(format!("{name} must not be asked for"))
        };
        let (data, config) = state_directories(
            Some(home.clone().into_os_string()),
            || platform("data"),
            || platform("config"),
        )
        .unwrap();
        assert_eq!((data.clone(), config.clone()), (home.clone(), home.clone()));
        let manager = Manager::new(config.clone()).unwrap();
        manager.save_settings(&Settings::default()).unwrap();
        assert!(home.join("settings.json").is_file());
        assert_eq!(manager.record_path(), home.join("serve-pid.json"));
        let store = storage::Store::new(config, data);
        let conversation = serde_json::json!({"id": "c1", "createdAt": 1, "updatedAt": 2, "systemPrompt": "fixed",
            "thinking": true, "messages": [{"role": "user", "content": "hi"}]});
        store.save("c1", &conversation).unwrap();
        assert!(home.join("conversations").join("c1.json").is_file());
        std::fs::remove_dir_all(&home).unwrap();
    }
    #[test]
    fn without_edge0_home_the_platform_directories_are_used() {
        let platform = (
            PathBuf::from("platform-data"),
            PathBuf::from("platform-config"),
        );
        for home in [None, Some(""), Some("  ")] {
            let chosen = state_directories::<String>(
                home.map(std::ffi::OsString::from),
                || Ok(platform.0.clone()),
                || Ok(platform.1.clone()),
            )
            .unwrap();
            assert_eq!(chosen, platform, "{home:?}");
        }
        let failed = state_directories::<String>(
            None,
            || Err("no data directory".into()),
            || Ok(PathBuf::new()),
        );
        assert_eq!(failed, Err("no data directory".into()));
    }
}
