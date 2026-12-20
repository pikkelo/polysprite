//! The system's own folder and save dialogs.
use std::path::{Path, PathBuf};

pub fn pick_folder(title: &str, folder: &Path) -> Option<PathBuf> {
    #[cfg(windows)]
    let picked = {
        use windows::Win32::UI::Shell::{FileOpenDialog, FOS_PICKFOLDERS};
        show(&FileOpenDialog, title, folder, FOS_PICKFOLDERS, None)
    };
    #[cfg(not(windows))]
    let picked = ask(
        &["--file-selection", "--directory", &format!("--title={title}"), &format!("--filename={}/", folder.display())],
        &["--getexistingdirectory", &folder.to_string_lossy(), "--title", title],
    );
    picked
}

pub fn save_zip(title: &str, folder: &Path, name: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    let picked = {
        use windows::Win32::UI::Shell::{FileSaveDialog, FOS_OVERWRITEPROMPT};
        show(&FileSaveDialog, title, folder, FOS_OVERWRITEPROMPT, Some(name))
    };
    #[cfg(not(windows))]
    let picked = {
        let file = folder.join(name).to_string_lossy().into_owned();
        ask(
            &["--file-selection", "--save", "--confirm-overwrite", &format!("--title={title}"), &format!("--filename={file}")],
            &["--getsavefilename", &file, "*.zip", "--title", title],
        )
    };
    picked
}

/// None when the user cancels, or the dialog can't open.
#[cfg(windows)]
fn show(
    class: &windows::core::GUID,
    title: &str,
    folder: &Path,
    options: windows::Win32::UI::Shell::FILEOPENDIALOGOPTIONS,
    zip_name: Option<&str>,
) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows::core::{w, HSTRING};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::Shell::{
        Common::COMDLG_FILTERSPEC, IFileDialog, IShellItem, SHCreateItemFromParsingName, FOS_FORCEFILESYSTEM, SIGDN_FILESYSPATH,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

    struct Com;
    impl Drop for Com {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }

    let run = || unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        let _com = Com;
        let dialog: IFileDialog = CoCreateInstance(class, None, CLSCTX_INPROC_SERVER)?;
        dialog.SetOptions(dialog.GetOptions()? | options | FOS_FORCEFILESYSTEM)?;
        dialog.SetTitle(&HSTRING::from(title))?;
        // The shell parses backslashes only; a folder that isn't there yet leaves the system's own choice.
        let start: PathBuf = folder.components().collect();
        if let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(&HSTRING::from(start.as_path()), None) {
            dialog.SetFolder(&item)?;
        }
        if let Some(name) = zip_name {
            dialog.SetFileTypes(&[COMDLG_FILTERSPEC { pszName: w!("Zip files"), pszSpec: w!("*.zip") }])?;
            dialog.SetDefaultExtension(w!("zip"))?;
            dialog.SetFileName(&HSTRING::from(name))?;
        }
        // The dialog blocks its owner, so that can only be a window of this app.
        let window = GetForegroundWindow();
        let mut process = 0;
        GetWindowThreadProcessId(window, Some(&mut process));
        dialog.Show((process == std::process::id()).then_some(window))?;
        let path = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
        let picked = PathBuf::from(std::ffi::OsString::from_wide(path.as_wide()));
        CoTaskMemFree(Some(path.0 as _));
        windows::core::Result::Ok(picked)
    };
    run().ok()
}

/// None when the user cancels, or the desktop has neither dialog tool.
#[cfg(not(windows))]
fn ask(zenity: &[&str], kdialog: &[&str]) -> Option<PathBuf> {
    use std::process::Command;
    let output = Command::new("zenity").args(zenity).output()
        .or_else(|_| Command::new("kdialog").args(kdialog).output()).ok()?;
    let picked = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    (output.status.success() && picked.is_absolute()).then_some(picked)
}
