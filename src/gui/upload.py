"""
Upload section for the LoupeAI Streamlit GUI.

Handles file upload widgets and saving uploaded files to a temp directory.
Files are uploaded one at a time: after each file is streamed to disk the
uploader widget is reset (by rotating its key), which forces Streamlit to
release the in-memory BytesIO buffer. This keeps peak RAM at ~1 file at a
time regardless of how many files are queued.
"""

import shutil
import tempfile
from pathlib import Path

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile


def _save_upload(uploaded_file: UploadedFile) -> str:
    """Saves a Streamlit UploadedFile to a temp directory and returns its path.

    Streams the file in 8 MB chunks to avoid loading the entire upload into RAM.

    Args:
        uploaded_file: file object returned by st.file_uploader.

    Returns:
        path (str): absolute path to the saved file.
    """
    tmp_dir = Path(tempfile.gettempdir()) / "loupeai"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dest = tmp_dir / uploaded_file.name
    with open(dest, "wb") as out:
        shutil.copyfileobj(uploaded_file, out, length=8 * 1024 * 1024)
    return str(dest)


def _render_local_files_picker(loaded: list[str], local_files: list[Path], local_paths: set[str]) -> None:
    """Renders the 'Available in data/raw/' section with select-all and per-file checkboxes.

    Side effects:
        - Reads and writes st.session_state["dataset_paths"].
        - Calls st.rerun() on selection change.

    Args:
        loaded (list[str]): currently selected file paths.
        local_files (list[Path]): files found in data/raw/.
        local_paths (set[str]): resolved string paths for local_files.
    """
    st.markdown("#### Available in data/raw/")
    all_selected = all(str(p.resolve()) in loaded for p in local_files)
    if st.checkbox("Select all", value=all_selected):
        if not all_selected:
            st.session_state["dataset_paths"] = list(
                dict.fromkeys([p for p in loaded if p not in local_paths] + [str(p.resolve()) for p in local_files])
            )
            st.session_state.pop("report", None)
            for lp in local_files:
                st.session_state[f"_chk_{lp.name}"] = True
            st.rerun()
    else:
        if all_selected:
            st.session_state["dataset_paths"] = [p for p in loaded if p not in local_paths]
            st.session_state.pop("report", None)
            for lp in local_files:
                st.session_state[f"_chk_{lp.name}"] = False
            st.rerun()

    new_loaded = [p for p in loaded if p not in local_paths]
    changed = False
    for local_path in local_files:
        path_str = str(local_path.resolve())
        size_mb = local_path.stat().st_size / (1024 * 1024)
        size_label = f"{size_mb / 1024:.2f} GB" if size_mb >= 1024 else f"{size_mb:.1f} MB"
        checkbox_key = f"_chk_{local_path.name}"
        # Seeding the widget state once so the key alone drives the checkbox — passing
        # value= alongside the key would conflict with the Select all/deselect writes.
        if checkbox_key not in st.session_state:
            st.session_state[checkbox_key] = path_str in loaded
        checked = st.checkbox(
            f"{local_path.name} — {size_label}",
            key=checkbox_key,
        )
        if checked:
            new_loaded.append(path_str)
        if checked != (path_str in loaded):
            changed = True
    if changed:
        new_paths = list(dict.fromkeys(new_loaded))
        if new_paths != st.session_state.get("dataset_paths", []):
            st.session_state["dataset_paths"] = new_paths
            st.session_state.pop("report", None)
        st.rerun()
    st.divider()


def _render_uploaded_files_list(loaded: list[str], local_paths: set[str]) -> None:
    """Renders the list of user-uploaded files with individual remove buttons.

    Side effects:
        - Reads and writes st.session_state["dataset_paths"].
        - Calls st.rerun() when a file is removed.

    Args:
        loaded (list[str]): currently selected file paths.
        local_paths (set[str]): resolved string paths of local data/raw/ files (excluded from list).
    """
    uploaded_only = [p for p in loaded if p not in local_paths]
    for i, p in enumerate(uploaded_only):
        col_name, col_rm = st.columns([5, 1])
        with col_name:
            path_obj = Path(p)
            if path_obj.exists():
                size_mb = path_obj.stat().st_size / (1024 * 1024)
                label = (
                    f"{path_obj.name} — {size_mb / 1024:.2f} GB"
                    if size_mb >= 1024
                    else f"{path_obj.name} — {size_mb:.1f} MB"
                )
                st.caption(f"✓ {label}")
            else:
                st.caption(f"✕ {p} — not found")
        with col_rm:
            if st.button("✕", key=f"_rm_{i}"):
                current = [x for x in loaded if x != p]
                st.session_state["dataset_paths"] = current
                st.session_state.pop("report", None)
                st.rerun()


def render_upload_section() -> None:
    """Renders the dataset upload section.

    Uses a single-file uploader with a rotating widget key so that each
    accepted file is saved to disk and the in-memory buffer is freed before
    the next file is uploaded.

    Side effects:
        - Reads and writes st.session_state["dataset_paths"] (list[str]).
        - Reads and writes st.session_state["_uploader_seq"] (int).
        - Calls st.rerun() when a file is saved or removed.
    """
    if "_uploader_seq" not in st.session_state:
        st.session_state["_uploader_seq"] = 0

    with st.container(border=True):
        st.markdown("## 1. Datasets")

        loaded = st.session_state.get("dataset_paths", [])
        local_files = (
            sorted(Path("data/raw").glob("*.json")) + sorted(Path("data/raw").glob("*.csv"))
            if Path("data/raw").is_dir()
            else []
        )
        local_paths = {str(p.resolve()) for p in local_files}

        if local_files:
            _render_local_files_picker(loaded=loaded, local_files=local_files, local_paths=local_paths)

        _render_uploaded_files_list(loaded=loaded, local_paths=local_paths)

        remaining_slots = 5 - len(loaded)
        if len(loaded) > 0:
            st.info(f"{len(loaded)}/5 files selected for analysis.")

        uploaded_file = st.file_uploader(
            f"Or upload a JSON or CSV file ({len(loaded)}/5 loaded)",
            type=["json", "csv"],
            accept_multiple_files=False,
            key=f"uploader_{st.session_state['_uploader_seq']}",
            disabled=remaining_slots <= 0,
        )

        if uploaded_file is not None:
            upload_error = None
            try:
                path = _save_upload(uploaded_file=uploaded_file)
            except OSError as e:
                upload_error = str(e)
                path = None

            if upload_error:
                st.error(f"Could not save file: {upload_error}")
            elif path and path not in loaded:
                loaded = loaded + [path]
                st.session_state["dataset_paths"] = loaded
                st.session_state.pop("report", None)
                # Rotate the widget key → Streamlit drops the old uploader and
                # its in-memory BytesIO, freeing RAM before the next upload.
                st.session_state["_uploader_seq"] += 1
                st.rerun()
