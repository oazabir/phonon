//! First-run download: fetch, verify, unpack, install.
//!
//! The fetch, verify, unpack and atomic-install loop lives in `phonon-fetch`, shared with the macOS
//! engine; this module binds it to the Windows/Linux data root and the shared TLS agent, and decides
//! what first run fetches.

use std::fs;
use std::path::PathBuf;

use anyhow::Result;

use crate::http;
use crate::paths;

pub use phonon_fetch::Progress;
use phonon_fetch::Component;

/// Where a component ends up once it is installed.
pub fn component_dir(component: &Component) -> PathBuf {
    phonon_fetch::component_dir(component, &paths::data_root())
}

/// The component's sentinel file. Callers run tools from this path.
pub fn sentinel_path(component: &Component) -> PathBuf {
    phonon_fetch::sentinel_path(component, &paths::data_root())
}

/// Whether the component is already installed.
pub fn installed(component: &Component) -> bool {
    phonon_fetch::installed(component, &paths::data_root())
}

/// Fetch and install one component. Returns immediately when it is already there.
pub fn ensure(component: &Component, on_progress: &mut dyn FnMut(Progress)) -> Result<PathBuf> {
    phonon_fetch::fetch_component(
        component,
        &paths::data_root(),
        http::agent(),
        &mut |progress| on_progress(progress.clone()),
    )
}

/// Remove verified downloads left behind by an install that predates their cleanup.
/// Only names the manifest knows are touched, and only once their component is
/// installed, so an interrupted first run still resumes without paying again.
fn remove_installed_downloads() {
    for component in crate::manifest::ALL {
        if !installed(component) {
            continue;
        }
        for asset in component.assets {
            let _ = fs::remove_file(paths::downloads().join(asset.name));
        }
    }
}

/// Fetch and install everything first run needs.
pub fn ensure_all(on_progress: &mut dyn FnMut(Progress)) -> Result<()> {
    #[cfg(all(target_os = "linux", not(target_arch = "x86_64")))]
    anyhow::bail!("the prebuilt Linux runtimes require x86_64");
    for component in crate::manifest::ALL {
        ensure(component, on_progress)?;
    }
    remove_installed_downloads();
    // Folders an earlier version installed and this one no longer reads.
    for dir in crate::manifest::SUPERSEDED {
        let path = paths::data_root().join(dir);
        if path.is_dir() {
            let _ = fs::remove_dir_all(&path);
        }
    }
    Ok(())
}
